#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/metrics/performance.hpp"
#include "quantBacktest/report/strategy_report.hpp"
#include "quantBacktest/validation/multiple_testing.hpp"
#include "quantBacktest/validation/overfitting.hpp"

#include "support/synthetic_market.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <regex>

namespace quantBacktest
{

    namespace
    {

        // A value path from Gaussian returns, its dates on weekdays.
        struct Path
        {
            std::vector<Date> dates;
            std::vector<Real> value;
            std::vector<Real> benchmark;
            std::vector<Real> cash;
        };

        Path path(Index days, Real drift, Real volatility, std::uint64_t seed, Real autocorrelation = 0.0)
        {
            std::mt19937_64 random(seed);
            std::normal_distribution<Real> z(0.0, 1.0);
            Path p;
            Date date = 14610; // 2010-01-01
            Real previous = 0.0;
            p.value.push_back(100.0);
            p.benchmark.push_back(0.0);
            p.cash.push_back(0.0);
            p.dates.push_back(date);
            for (Index t = 1; t < days; ++t)
            {
                date += date % 7 == 1 ? 3 : 1; // 1970-01-01 is a Thursday: skip the weekend after a Friday
                const Real market = 0.0003 + 0.01 * z(random);
                const Real shock = drift + volatility * z(random);
                const Real r = autocorrelation * previous + 0.5 * market + shock;
                previous = r;
                p.dates.push_back(date);
                p.value.push_back(p.value.back() * (1.0 + r));
                p.benchmark.push_back(market);
                p.cash.push_back(0.00008);
            }
            return p;
        }

        ReportConfig config(Index replications = 200)
        {
            ReportConfig c;
            c.performance.bootstrap.replications = replications;
            c.performance.bootstrap.mean_block_length = 5.0;
            c.performance.bootstrap.seed = 7;
            c.drawdown_paths = 500;
            return c;
        }

        void expectNamed(const StrategyReport &report)
        {
            for (const ReportSection &section : report.sections)
            {
                for (const NamedEstimate &f : section.figures)
                {
                    EXPECT_FALSE(f.estimate.method.empty()) << section.name << "." << f.name;
                    EXPECT_FALSE(f.estimate.convention.empty()) << section.name << "." << f.name;
                    EXPECT_FALSE(f.estimate.unit.empty()) << section.name << "." << f.name;
                    // A percentile interval of the bootstrap may leave out a
                    // biased statistic such as the drawdown; the others hold it.
                    if (f.estimate.method.find("bootstrap") == std::string::npos)
                    {
                        EXPECT_LE(f.estimate.lower, f.estimate.value + 1e-12) << section.name << "." << f.name;
                        EXPECT_GE(f.estimate.upper, f.estimate.value - 1e-12) << section.name << "." << f.name;
                    }
                }
                for (const Series &s : section.charts)
                {
                    EXPECT_EQ(s.x.size(), s.y.size()) << section.name << "." << s.name;
                    EXPECT_FALSE(s.convention.empty()) << section.name << "." << s.name;
                    EXPECT_FALSE(s.unit.empty()) << section.name << "." << s.name;
                }
            }
        }

    } // namespace

    TEST(ChartSampling, KeepsTheEndsAndTheExtremesWithinTheDeclaredSize)
    {
        std::vector<Real> y(2520);
        for (Index t = 0; t < y.size(); ++t)
        {
            y[t] = std::sin(0.013 * static_cast<Real>(t)) + (t == 777 ? -5.0 : 0.0) + (t == 1001 ? 4.0 : 0.0);
        }
        const std::vector<Index> keep = sample_indices(y, 252.0, 52.0);
        EXPECT_EQ(keep.front(), 0u);
        EXPECT_EQ(keep.back(), y.size() - 1);
        EXPECT_TRUE(std::is_sorted(keep.begin(), keep.end()));
        EXPECT_NE(std::find(keep.begin(), keep.end(), 777u), keep.end());
        EXPECT_NE(std::find(keep.begin(), keep.end(), 1001u), keep.end());
        // Ten years at 52 points a year, plus at most four kept points.
        EXPECT_LE(keep.size(), 10u * 52u + 4u);
        EXPECT_GE(keep.size(), 10u * 50u);
    }

    TEST(ChartSampling, AnExtremeTiedToRoundingKeepsItsFirstPeriod)
    {
        // A fully invested book: gross exposure 1 to the last bits, whose
        // largest value is a matter of rounding (#84). Two builds that round
        // differently keep the same dates.
        std::vector<Real> a(400, 0.6), b(400, 0.6);
        a[100] = b[100] = 1.0;
        a[150] = 1.0 + 2.0 * std::numeric_limits<Real>::epsilon();
        b[260] = 1.0 + 3.0 * std::numeric_limits<Real>::epsilon();
        a[30] = b[30] = 0.1;
        a[31] = b[31] = 0.1 - 1e-16;
        const std::vector<Index> ka = sample_indices(a, 252.0, 12.0);
        const std::vector<Index> kb = sample_indices(b, 252.0, 12.0);
        EXPECT_EQ(ka, kb);
        EXPECT_NE(std::find(ka.begin(), ka.end(), 100u), ka.end());
        EXPECT_NE(std::find(ka.begin(), ka.end(), 30u), ka.end());
        EXPECT_EQ(std::find(ka.begin(), ka.end(), 150u), ka.end());
    }

    TEST(DrawdownEpisodes, DeepestIsTheMaxDrawdownAndEpisodesDoNotOverlap)
    {
        const Path p = path(1500, 0.0, 0.012, 1);
        const std::vector<DrawdownEpisode> episodes = drawdown_episodes(p.value);
        ASSERT_FALSE(episodes.empty());
        EXPECT_DOUBLE_EQ(episodes.front().depth, max_drawdown(p.value));
        for (Index k = 1; k < episodes.size(); ++k)
        {
            EXPECT_LE(episodes[k - 1].depth, episodes[k].depth);
        }
        for (const DrawdownEpisode &e : episodes)
        {
            EXPECT_LT(e.peak, e.trough);
            EXPECT_TRUE(e.recovery == npos || e.recovery > e.trough);
            if (e.recovery != npos)
            {
                EXPECT_GE(p.value[e.recovery], p.value[e.peak]);
            }
        }
    }

    // Magdon-Ismail, Atiya, Pratap and Abu-Mostafa (2004): E[D] = 2 gamma
    // sigma sqrt(T) for no drift (eq. 16), and the asymptotes of eq. (8) with
    // x = mu^2 T / (2 sigma^2): (2 sigma^2 / mu) (log(x) / 4 + 0.49088) for
    // mu > 0, (2 sigma^2 / |mu|) (x + 1/2) for mu < 0. A random walk observed
    // once a step falls a little short of the continuous maximum.
    TEST(ExpectedMaxDrawdown, MatchesTheBrownianMotionOfMagdonIsmail)
    {
        const Real gamma = std::sqrt(M_PI / 8.0);
        {
            const Index steps = 2000;
            const ExpectedDrawdown e = expected_max_drawdown(0.0, 1.0, steps, 0.0, 2000, 3, 4);
            const Real exact = 2.0 * gamma * std::sqrt(static_cast<Real>(steps));
            EXPECT_LT(e.mean, exact);
            EXPECT_NEAR(e.mean, exact, 0.04 * exact);
            EXPECT_DOUBLE_EQ(e.exceedance, 1.0);
        }
        {
            const Real mu = 0.05;
            const Index steps = 16000; // x = 20
            const ExpectedDrawdown e = expected_max_drawdown(mu, 1.0, steps, 0.0, 1000, 4, 4);
            const Real x = mu * mu * static_cast<Real>(steps) / 2.0;
            const Real asymptote = 2.0 / mu * (0.25 * std::log(x) + 0.49088);
            EXPECT_NEAR(e.mean, asymptote, 0.06 * asymptote);
        }
        {
            const Real mu = -0.05;
            const Index steps = 8000; // x = 10
            const ExpectedDrawdown e = expected_max_drawdown(mu, 1.0, steps, 0.0, 500, 5, 4);
            const Real x = mu * mu * static_cast<Real>(steps) / 2.0;
            const Real asymptote = 2.0 / -mu * (x + 0.5);
            EXPECT_NEAR(e.mean, asymptote, 0.03 * asymptote);
        }
    }

    TEST(ExpectedMaxDrawdown, DoesNotDependOnTheThreads)
    {
        const ExpectedDrawdown one = expected_max_drawdown(0.0002, 0.01, 1000, 0.1, 300, 9, 1);
        const ExpectedDrawdown four = expected_max_drawdown(0.0002, 0.01, 1000, 0.1, 300, 9, 4);
        EXPECT_EQ(one.mean, four.mean);
        EXPECT_EQ(one.standard_error, four.standard_error);
        EXPECT_EQ(one.exceedance, four.exceedance);
    }

    // Goetzmann et al. (2007): with a constant gross excess ratio R, the
    // measure is ln(R) per period, annualised, at any risk aversion; and a
    // mean-preserving spread lowers it.
    TEST(Mppm, IsTheLogExcessReturnWithoutRiskAndPenalisesASpread)
    {
        const std::vector<Real> cash(100, 0.0001);
        const std::vector<Real> flat(100, 0.0005);
        const Real expected = 252.0 * std::log(1.0005 / 1.0001);
        EXPECT_NEAR(mppm(flat, cash, 3.0, 252.0), expected, 1e-10);
        EXPECT_NEAR(mppm(flat, cash, 2.0, 252.0), expected, 1e-10);
        std::vector<Real> spread(100);
        for (Index t = 0; t < spread.size(); ++t)
        {
            spread[t] = 0.0005 + (t % 2 == 0 ? 0.01 : -0.01);
        }
        EXPECT_LT(mppm(spread, cash, 3.0, 252.0), expected);
        EXPECT_LT(mppm(spread, cash, 4.0, 252.0), mppm(spread, cash, 2.0, 252.0));
    }

    TEST(Smoothing, TimeAggregationFollowsGetmanskyLoMakarov)
    {
        EXPECT_DOUBLE_EQ(sharpe_time_aggregation({}, 252.0), std::sqrt(252.0));
        const std::vector<Real> rho{0.3};
        EXPECT_DOUBLE_EQ(sharpe_time_aggregation(rho, 12.0), 12.0 / std::sqrt(12.0 + 2.0 * 11.0 * 0.3));
        // Positive autocorrelation shrinks the annualised Sharpe ratio.
        EXPECT_LT(sharpe_time_aggregation(rho, 252.0), std::sqrt(252.0));
    }

    // Size of the Ljung-Box test: on independent returns, it rejects at 5 %
    // about 5 % of the time; it rejects smoothed returns.
    TEST(Smoothing, LjungBoxHasItsSizeAndItsPower)
    {
        Index rejections = 0;
        const Index trials = 400;
        for (Index k = 0; k < trials; ++k)
        {
            const Path p = path(500, 0.0, 0.01, 100 + k);
            const std::vector<Real> r = simple_returns(p.value);
            rejections += ljung_box_p_value(autocorrelations(r, 10), r.size()) < 0.05 ? 1 : 0;
        }
        const Real rate = static_cast<Real>(rejections) / static_cast<Real>(trials);
        EXPECT_NEAR(rate, 0.05, 0.035);
        const Path smooth = path(1000, 0.0, 0.01, 5, 0.3);
        const std::vector<Real> r = simple_returns(smooth.value);
        EXPECT_LT(ljung_box_p_value(autocorrelations(r, 10), r.size()), 1e-6);
    }

    TEST(StrategyReport, ChartsAgreeWithTheFigures)
    {
        const Path p = path(1300, 0.0002, 0.008, 11);
        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        in.cash_rate = p.cash;
        in.benchmark = p.benchmark;
        const StrategyReport report = strategy_report(in, config());
        expectNamed(report);

        const ReportSection *drawdowns = report.section("drawdowns");
        ASSERT_NE(drawdowns, nullptr);
        const Series *under = drawdowns->chart("underwater");
        ASSERT_NE(under, nullptr);
        EXPECT_DOUBLE_EQ(under->y.back(), drawdowns->figure("current_drawdown")->value);
        EXPECT_DOUBLE_EQ(*std::min_element(under->y.begin(), under->y.end()), drawdowns->figure("max_drawdown")->value);
        EXPECT_DOUBLE_EQ(drawdowns->figure("max_drawdown")->value, max_drawdown(p.value));
        EXPECT_DOUBLE_EQ(drawdowns->table("deepest")->columns[3].values.front(), max_drawdown(p.value));
        EXPECT_EQ(under->x.back(), static_cast<Real>(p.dates.back()));

        // The months compound to the year, and the years to the run.
        const Table *monthly = report.section("calendar")->table("monthly");
        ASSERT_NE(monthly, nullptr);
        Real run = 1.0;
        for (Index row = 0; row < monthly->columns[0].values.size(); ++row)
        {
            Real growth = 1.0;
            for (Index m = 1; m <= 12; ++m)
            {
                const Real cell = monthly->columns[m].values[row];
                growth *= std::isnan(cell) ? 1.0 : 1.0 + cell;
            }
            EXPECT_NEAR(growth - 1.0, monthly->columns[13].values[row], 1e-12);
            run *= growth;
        }
        EXPECT_NEAR(run, p.value.back() / p.value.front(), 1e-9);

        // The last point of the log wealth is the log of the total growth.
        const Series *wealth = report.section("wealth")->chart("strategy");
        EXPECT_NEAR(wealth->y.back(), std::log(p.value.back() / p.value.front()), 1e-12);

        // The bounds of every chart over time: at most the declared points.
        for (const ReportSection &section : report.sections)
        {
            for (const Series &s : section.charts)
            {
                if (s.x_unit == "date")
                {
                    EXPECT_LE(s.x.size(), static_cast<Index>(std::ceil(1300.0 / 252.0 * 52.0)) + 5) << s.name;
                }
            }
        }
    }

    TEST(StrategyReport, EverySectionIsThereAndOptionalInputsAreOmittedWithAReason)
    {
        const Path p = path(400, 0.0002, 0.01, 12);
        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        const StrategyReport report = strategy_report(in, config(0));
        std::vector<std::string> names;
        for (const ReportSection &s : report.sections)
        {
            names.push_back(s.name);
        }
        EXPECT_EQ(names, (std::vector<std::string>{"identity", "headline", "wealth", "drawdowns", "rolling", "calendar", "distribution", "smoothing",
                                                   "manipulation_proof", "exposure", "attribution", "costs", "crises", "validation"}));
        const auto omitted = [&](const std::string &name)
        {
            return std::any_of(report.omitted.begin(), report.omitted.end(), [&](const OmittedMetric &o)
                               { return o.name == name && !o.reason.empty(); });
        };
        EXPECT_TRUE(omitted("validation.deflated_sharpe_ratio"));
        EXPECT_TRUE(omitted("wealth.benchmark"));
        EXPECT_TRUE(omitted("attribution.alpha"));
        EXPECT_TRUE(omitted("exposure.gross"));
        EXPECT_TRUE(omitted("costs.capacity"));
        EXPECT_TRUE(omitted("costs.break_even_capital"));
        EXPECT_TRUE(omitted("costs.cost_sensitivity"));
        EXPECT_TRUE(omitted("crises.windows"));
        // No bootstrap: the figures whose only interval is a bootstrap one
        // are omitted, never shown without an interval.
        EXPECT_TRUE(omitted("distribution.hit_rate"));
        EXPECT_TRUE(omitted("manipulation_proof.mppm"));
        EXPECT_EQ(report.section("validation")->figures.size(), 0u);
        EXPECT_EQ(report.section("manipulation_proof")->figures.size(), 0u);
    }

    // B16: the report lays out the curves it is given, with their intervals
    // as bands, and says why the break-even capital is missing.
    TEST(StrategyReport, LaysOutTheCapacityCurveAndTheCostSensitivity)
    {
        const Path p = path(400, 0.0002, 0.01, 14);
        const auto point = [](Real at, Real sharpe, Real excess)
        {
            CostPoint out;
            out.at = at;
            out.sharpe = {sharpe, 0.1, sharpe - 0.2, sharpe + 0.2, 0.95, "m", "c", "annualised Sharpe ratio"};
            out.excess_return = {excess, 0.05, excess - 0.1, excess + 0.1, 0.95, "m", "c", "annualised return"};
            out.annual_cost_bps = 10.0 * at / 1e6;
            out.annual_impact_bps = 8.0 * at / 1e6;
            out.annualized_turnover = 4.0;
            return out;
        };
        CapacityCurve capacity;
        capacity.points = {point(1e6, 1.0, 0.1), point(1e8, 0.5, 0.05), point(1e10, -0.2, -0.02)};
        capacity.break_even_capital = Estimate{3e9, std::numeric_limits<Real>::quiet_NaN(), 1e9, 6e9, 0.95, "test inversion", "c", "currency"};
        capacity.convention = "one run per capital";
        CostSensitivity sensitivity;
        sensitivity.points = {point(0.0, 1.0, 0.1), point(0.001, 0.8, 0.08)};
        sensitivity.convention = "one run per cost";

        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        in.capacity = &capacity;
        in.cost_sensitivity = &sensitivity;
        const StrategyReport report = strategy_report(in, config(0));
        expectNamed(report);
        const ReportSection &costs = *report.section("costs");
        ASSERT_NE(costs.figure("break_even_capital"), nullptr);
        EXPECT_EQ(costs.figure("break_even_capital")->value, 3e9);
        const Series *chart = costs.chart("capacity");
        ASSERT_NE(chart, nullptr);
        EXPECT_EQ(chart->x_unit, "currency");
        EXPECT_EQ(chart->x, (std::vector<Real>{1e6, 1e8, 1e10}));
        EXPECT_EQ(chart->y, (std::vector<Real>{1.0, 0.5, -0.2}));
        EXPECT_EQ(chart->lower[1], 0.3);
        EXPECT_EQ(costs.chart("capacity_excess_return")->y[2], -0.02);
        EXPECT_EQ(costs.chart("cost_sensitivity")->x, (std::vector<Real>{0.0, 0.001}));
        const Table *table = costs.table("capacity");
        ASSERT_NE(table, nullptr);
        EXPECT_EQ(table->columns.front().name, "capital");
        EXPECT_EQ(table->columns[5].name, "annual_cost_bps");
        EXPECT_EQ(table->columns[5].values[1], 1000.0);
        EXPECT_TRUE(std::isnan(table->columns.back().values[0]));
        EXPECT_NE(costs.table("cost_sensitivity"), nullptr);

        // A curve that does not bracket its break-even: the report says why.
        capacity.break_even_capital.reset();
        capacity.break_even_omitted = "the net excess return is positive at every capital of the grid";
        in.cost_sensitivity = nullptr;
        const StrategyReport partial = strategy_report(in, config(0));
        const auto reason = [&](const std::string &name)
        {
            for (const OmittedMetric &o : partial.omitted)
            {
                if (o.name == name)
                {
                    return o.reason;
                }
            }
            return std::string();
        };
        EXPECT_EQ(reason("costs.break_even_capital"), capacity.break_even_omitted);
        EXPECT_NE(reason("costs.cost_sensitivity").find("run cost_sensitivity"), std::string::npos);

        // Intervals at another level than the report's are refused.
        capacity.points[1].sharpe.confidence = 0.9;
        EXPECT_THROW(strategy_report(in, config(0)), Error);
    }

    TEST(StrategyReport, OneTrialIsNotDeflated)
    {
        const Path p = path(600, 0.0002, 0.01, 13);
        std::vector<Real> returns = simple_returns(p.value);
        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        in.trials = MatrixView(returns.data(), returns.size(), 1);
        const StrategyReport report = strategy_report(in, config(0));
        EXPECT_EQ(report.section("validation")->figure("deflated_sharpe_ratio"), nullptr);
        EXPECT_FALSE(report.section("validation")->omitted.empty());
    }

    // Issue #739 of quant-modeling: trials on other windows add to N in the
    // expected maximum Sharpe ratio (Bailey and Lopez de Prado 2014, eq. 2),
    // the deflated Sharpe ratios and the minimum backtest length; the
    // dispersion of the Sharpe ratios stays that of the columns.
    TEST(StrategyReport, TrialsOnOtherWindowsRaiseTheNumberOfTrials)
    {
        const Path p = path(600, 0.0004, 0.01, 21);
        const std::vector<Real> run = simple_returns(p.value);
        const Index rows = run.size();
        const Index cols = 4;
        std::mt19937_64 random(22);
        std::normal_distribution<Real> z(0.0, 0.01);
        std::vector<Real> trials(rows * cols);
        for (Index t = 0; t < rows; ++t)
        {
            trials[t * cols] = run[t];
            for (Index j = 1; j < cols; ++j)
            {
                trials[t * cols + j] = z(random);
            }
        }
        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        in.cash_rate = p.cash;
        in.trials = MatrixView(trials.data(), rows, cols);
        in.chosen_trial = 0;
        const StrategyReport aligned = strategy_report(in, config(0));
        in.other_trials = 6;
        const StrategyReport wider = strategy_report(in, config(0));
        const ReportSection *a = aligned.section("validation");
        const ReportSection *w = wider.section("validation");
        EXPECT_EQ(a->figure("trials")->value, 4.0);
        EXPECT_EQ(w->figure("trials")->value, 10.0);
        EXPECT_NE(w->figure("trials")->convention.find("6 trials on other windows"), std::string::npos);
        // The same dispersion, read back from the aligned threshold, gives the
        // wider one with N = 10.
        const Real deviation = a->figure("expected_maximum_sharpe")->value / expected_maximum_sharpe(4, 1.0);
        EXPECT_NEAR(w->figure("expected_maximum_sharpe")->value, expected_maximum_sharpe(10, deviation), 1e-12);
        EXPECT_NE(w->figure("expected_maximum_sharpe")->method.find("not in the dispersion"), std::string::npos);
        EXPECT_LT(w->figure("deflated_sharpe_ratio")->value, a->figure("deflated_sharpe_ratio")->value);
        EXPECT_LT(w->figure("best_trial_deflated_sharpe_ratio")->value, a->figure("best_trial_deflated_sharpe_ratio")->value);
        // The minimum backtest length depends on N alone: it counts them too.
        ASSERT_NE(w->figure("minimum_backtest_length"), nullptr);
        EXPECT_GT(w->figure("minimum_backtest_length")->value, a->figure("minimum_backtest_length")->value);
        EXPECT_NE(w->figure("minimum_backtest_length")->method.find("for 10 trials"), std::string::npos);
        // So does the haircut Sharpe ratio (quant-modeling #767), on the same
        // N: Bonferroni multiplies the p-value of the run by it. The expected
        // value is recomputed from the run.
        std::vector<Real> excess(run);
        for (Index t = 0; t < rows; ++t)
        {
            excess[t] -= p.cash[t + 1];
        }
        HaircutConfig haircut;
        haircut.observations = rows;
        haircut.periods_per_year = 252.0;
        haircut.tests = 10;
        const HaircutSharpe ten = haircut_sharpe_ratio(sharpe_ratio(excess) * std::sqrt(252.0), haircut);
        EXPECT_DOUBLE_EQ(w->figure("haircut_sharpe_ratio_bonferroni")->value, ten.bonferroni.sharpe);
        EXPECT_LT(w->figure("haircut_sharpe_ratio_bonferroni")->value, a->figure("haircut_sharpe_ratio_bonferroni")->value);
        EXPECT_NE(w->figure("haircut_sharpe_ratio_bhy")->method.find(", 10 tests"), std::string::npos);
        EXPECT_NE(a->figure("haircut_sharpe_ratio_bhy")->method.find(", 4 tests"), std::string::npos);
        // The clustering stays on the columns, and says it.
        EXPECT_EQ(w->figure("effective_trials")->value, a->figure("effective_trials")->value);
        EXPECT_NE(w->figure("effective_trials")->method.find("without the 6 trials on other windows"), std::string::npos);
        EXPECT_EQ(a->figure("effective_trials")->method.find("other windows"), std::string::npos);
        // The walk-forward and the rest read the columns only.
        EXPECT_EQ(w->figure("probability_of_backtest_overfitting")->value, a->figure("probability_of_backtest_overfitting")->value);
    }

    // Issue #76: every count of the validation section agrees with its noun.
    TEST(StrategyReport, CountsAgreeWithTheirNouns)
    {
        const Path p = path(600, 0.0004, 0.01, 21);
        const std::vector<Real> run = simple_returns(p.value);
        const Index rows = run.size();
        std::mt19937_64 random(23);
        std::normal_distribution<Real> z(0.0, 0.01);
        std::vector<Real> trials;
        for (const Real r : run)
        {
            trials.push_back(r);
            trials.push_back(z(random));
        }
        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        in.cash_rate = p.cash;
        in.trials = MatrixView(trials.data(), rows, 2);
        in.chosen_trial = 0;
        const std::regex plural("(^|[^0-9.])1 (other )?(trials|columns|tests|periods|steps|paths|groups|splits|blocks|assets|factors)\\b");
        for (const Index others : {Index{0}, Index{1}, Index{2}})
        {
            in.other_trials = others;
            const StrategyReport report = strategy_report(in, config(50));
            const ReportSection *s = report.section("validation");
            for (const NamedEstimate &f : s->figures)
            {
                EXPECT_FALSE(std::regex_search(f.estimate.method + " | " + f.estimate.convention, plural))
                    << f.name << ": " << f.estimate.method << " | " << f.estimate.convention;
            }
            for (const OmittedMetric &o : s->omitted)
            {
                EXPECT_FALSE(std::regex_search(o.reason, plural)) << o.name << ": " << o.reason;
            }
            if (others > 0)
            {
                const std::string &text = s->figure("trials")->convention;
                EXPECT_NE(text.find(others == 1 ? "1 trial on other windows" : "2 trials on other windows"), std::string::npos) << text;
            }
        }
    }

    // Issue #63: each omission says why that figure is missing, not why
    // another one is.
    TEST(StrategyReport, EachOmissionStatesItsOwnReason)
    {
        const Path p = path(600, 0.0002, 0.01, 16);
        std::vector<Real> returns = simple_returns(p.value);
        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        const StrategyReport without = strategy_report(in, config(0));
        in.trials = MatrixView(returns.data(), returns.size(), 1);
        const StrategyReport one = strategy_report(in, config(0));
        const std::vector<std::pair<std::string, std::string>> subjects{{"deflated_sharpe_ratio", "deflated Sharpe ratio"},
                                                                        {"walk_forward", "walk-forward"},
                                                                        {"cpcv", "cross-validation"},
                                                                        {"probability_of_backtest_overfitting", "probability of backtest overfitting"}};
        for (const StrategyReport *report : {&without, &one})
        {
            const ReportSection *validation = report->section("validation");
            for (const OmittedMetric &o : validation->omitted)
            {
                for (const auto &[name, subject] : subjects)
                {
                    const bool mentions = o.reason.find(subject) != std::string::npos;
                    EXPECT_EQ(mentions, o.name == name) << o.name << ": " << o.reason;
                }
            }
            EXPECT_EQ(validation->omitted.size(), subjects.size());
        }
        // Over every omission of the report: a reason is never empty.
        for (const ReportSection &section : without.sections)
        {
            for (const OmittedMetric &o : section.omitted)
            {
                EXPECT_FALSE(o.reason.empty()) << section.name << "." << o.name;
            }
        }
    }

    // Issue #63: published factors end before the run. The regressions run on
    // the periods where every factor is given, and say so; the result is
    // that of the run cut to those periods.
    TEST(StrategyReport, FactorsThatEndBeforeTheRunAreRegressedOnTheCommonWindow)
    {
        const Path p = path(700, 0.0002, 0.01, 17);
        const Index days = p.dates.size();
        const Index given = 560;
        std::vector<Real> factors(days * 2, std::numeric_limits<Real>::quiet_NaN());
        for (Index t = 1; t < given; ++t)
        {
            factors[t * 2] = p.benchmark[t] - p.cash[t];
            factors[t * 2 + 1] = 0.01 * std::sin(static_cast<Real>(t));
        }
        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        in.cash_rate = p.cash;
        in.factors = MatrixView(factors.data(), days, 2);
        in.factor_names = {"market", "other"};
        in.market_factor = 0;
        ReportConfig c = config(0);
        c.rolling_window = 100;
        c.newey_west_lags = 3;
        const StrategyReport report = strategy_report(in, c);
        const ReportSection *attribution = report.section("attribution");
        const Estimate *alpha = attribution->figure("alpha");
        ASSERT_NE(alpha, nullptr);
        EXPECT_NE(alpha->convention.find("on the " + std::to_string(given - 1) + " of the " + std::to_string(days - 1) + " periods"), std::string::npos)
            << alpha->convention;
        EXPECT_NE(attribution->figure("treynor_mazuy beta market squared"), nullptr);
        ASSERT_NE(attribution->chart("rolling_beta market"), nullptr);
        EXPECT_LE(attribution->chart("rolling_beta market")->x.back(), static_cast<Real>(p.dates[given - 1]));

        // The same regression on the run cut where the factors end.
        ReportInputs cut = in;
        cut.dates = std::span<const Date>(p.dates.data(), given);
        cut.value = std::span<const Real>(p.value.data(), given);
        cut.cash_rate = std::span<const Real>(p.cash.data(), given);
        cut.factors = MatrixView(factors.data(), given, 2);
        const StrategyReport reference = strategy_report(cut, c);
        for (const char *name : {"alpha", "beta market", "beta other", "r_squared", "henriksson_merton alpha"})
        {
            const Estimate *a = attribution->figure(name);
            const Estimate *b = reference.section("attribution")->figure(name);
            ASSERT_NE(a, nullptr) << name;
            ASSERT_NE(b, nullptr) << name;
            EXPECT_EQ(a->value, b->value) << name;
            EXPECT_EQ(a->standard_error, b->standard_error) << name;
        }

        // Too few periods with every factor: omitted with the count.
        std::fill(factors.begin() + 2 * 4, factors.end(), std::numeric_limits<Real>::quiet_NaN());
        const StrategyReport sparse = strategy_report(in, c);
        EXPECT_EQ(sparse.section("attribution")->figure("alpha"), nullptr);
        ASSERT_FALSE(sparse.section("attribution")->omitted.empty());
        EXPECT_NE(sparse.section("attribution")->omitted.front().reason.find("3 of the"), std::string::npos);
    }

    TEST(StrategyReport, SmoothedReturnsGetTheAdjustedSharpeRatio)
    {
        const Path smooth = path(1500, 0.0004, 0.006, 14, 0.4);
        ReportInputs in;
        in.dates = smooth.dates;
        in.value = smooth.value;
        const StrategyReport report = strategy_report(in, config(0));
        const ReportSection *s = report.section("smoothing");
        const Estimate *adjusted = s->figure("smoothed_sharpe_ratio");
        ASSERT_NE(adjusted, nullptr);
        const Estimate *headline = report.section("headline")->figure("sharpe_ratio");
        EXPECT_LT(adjusted->value, headline->value);

        const Path plain = path(1500, 0.0004, 0.006, 15);
        in.dates = plain.dates;
        in.value = plain.value;
        const StrategyReport other = strategy_report(in, config(0));
        // At 5 %, the test may reject an uncorrelated series; this seed does not.
        EXPECT_EQ(other.section("smoothing")->figure("smoothed_sharpe_ratio"), nullptr);
    }

    // The report of an engine run, with every optional input: the exposure,
    // the comparison runs, the factors, the trials and the crises.
    TEST(StrategyReport, ReadsAFullRun)
    {
        testing::SyntheticMarket m = testing::makeMarket(900, 8, 16);
        const ProportionalCost cost(0.001);
        AllocationConfig allocation;
        allocation.method = AllocationMethod::MinimumVariance;
        allocation.lookback = 60;
        allocation.rebalancing.calendar.every = 20;
        BacktestConfig backtest;
        backtest.initial_capital = 1e6;
        backtest.costs = &cost;
        const ComparedRuns runs = run_with_comparisons(m.data(), allocation, backtest);
        const CostSummary summary = summarize_costs(runs.strategy, *runs.gross, m.cashRate, 0, 252.0, 0.95);

        const Index days = runs.strategy.value.size();
        std::vector<Real> benchmark(days, 0.0);
        std::vector<Real> factors(days * 2, 0.0);
        for (Index t = 1; t < days; ++t)
        {
            benchmark[t] = runs.equal_weight.value[t] / runs.equal_weight.value[t - 1] - 1.0;
            factors[t * 2] = benchmark[t] - m.cashRate[t];
            factors[t * 2 + 1] = 0.5 * std::sin(static_cast<Real>(t)) * 0.01;
        }
        std::vector<Real> trials;
        for (Index t = 1; t < days; ++t)
        {
            trials.push_back(runs.strategy.value[t] / runs.strategy.value[t - 1] - 1.0);
            trials.push_back(benchmark[t]);
            trials.push_back(runs.buy_and_hold->value[t] / runs.buy_and_hold->value[t - 1] - 1.0);
        }

        ReportInputs in;
        in.dates = runs.strategy.dates;
        in.value = runs.strategy.value;
        in.gross_value = runs.gross->value;
        in.equal_weight_value = runs.equal_weight.value;
        in.buy_and_hold_value = runs.buy_and_hold->value;
        in.cash_rate = m.cashRate;
        in.benchmark = benchmark;
        in.exposure = MatrixView(runs.strategy.exposure.data(), days, runs.strategy.assets);
        in.costs = runs.strategy.costs;
        in.turnover = runs.strategy.turnover;
        in.cost_summary = summary;
        in.factors = MatrixView(factors.data(), days, 2);
        in.factor_names = {"market", "other"};
        in.market_factor = 0;
        in.trials = MatrixView(trials.data(), days - 1, 3);
        in.chosen_trial = 0;
        in.crises = {{"window", runs.strategy.dates[300], runs.strategy.dates[400]},
                     {"outside", runs.strategy.dates.back() + 10, runs.strategy.dates.back() + 40}};
        ReportConfig c = config(100);
        c.validation.train = 200;
        c.validation.test = 50;
        c.validation.blocks = 8;
        const StrategyReport report = strategy_report(in, c);
        expectNamed(report);

        // A long-only fully invested book: gross and net exposure near one,
        // and the weights of the engine sum to the net exposure.
        const ReportSection *exposure = report.section("exposure");
        EXPECT_GT(exposure->figure("average_gross_exposure")->value, 0.9);
        EXPECT_LE(exposure->figure("average_gross_exposure")->value, 1.0 + 1e-9);
        EXPECT_NEAR(exposure->figure("average_net_exposure")->value, exposure->figure("average_gross_exposure")->value, 1e-12);
        EXPECT_NEAR(exposure->figure("annualized_turnover")->value, summary.annualized_turnover, 1e-12);
        for (const char *figure : {"alpha", "beta market", "treynor_mazuy beta market squared", "henriksson_merton beta max(-market, 0)"})
        {
            EXPECT_NE(report.section("attribution")->figure(figure), nullptr) << figure;
        }
        EXPECT_NE(report.section("crises")->figure("window return"), nullptr);
        EXPECT_NE(report.section("crises")->figure("window beta"), nullptr);
        EXPECT_EQ(report.section("crises")->figure("outside return"), nullptr);
        const ReportSection *validation = report.section("validation");
        EXPECT_NE(validation->figure("deflated_sharpe_ratio"), nullptr);
        EXPECT_NE(validation->figure("walk_forward_sharpe_ratio"), nullptr);
        EXPECT_NE(validation->figure("cpcv_median_path_sharpe"), nullptr);
        EXPECT_NE(validation->figure("probability_of_backtest_overfitting"), nullptr);
        // Work package B15: the trials against cash, corrected for their
        // number. Column 0 is the run itself.
        for (const char *figure : {"reality_check_p_value", "spa_p_value", "stepm_discoveries", "model_confidence_set_size", "holm_discoveries",
                                   "false_discovery_rate_discoveries", "haircut_sharpe_ratio_bhy", "effective_trials"})
        {
            EXPECT_NE(validation->figure(figure), nullptr) << figure;
        }
        const Table *trialTable = validation->table("trials");
        ASSERT_NE(trialTable, nullptr);
        EXPECT_EQ(trialTable->columns.front().values.size(), 3u);
        EXPECT_NE(validation->figure("haircut_sharpe_ratio_bonferroni")->method.find("2 other trials"), std::string::npos);
        const Real spa = validation->figure("spa_p_value")->value;
        EXPECT_GE(validation->figure("reality_check_p_value")->value + 1e-12, 0.0);
        EXPECT_TRUE(spa >= 0.0 && spa <= 1.0);
        EXPECT_NE(report.section("costs")->figure("cost_drag"), nullptr);
        EXPECT_GT(report.section("costs")->figure("cost_drag")->value, 0.0);
        EXPECT_NE(report.section("wealth")->chart("gross"), nullptr);
    }

    TEST(StrategyReport, IsDeterministic)
    {
        const Path p = path(500, 0.0002, 0.01, 17);
        ReportInputs in;
        in.dates = p.dates;
        in.value = p.value;
        in.benchmark = p.benchmark;
        ReportConfig one = config(100);
        ReportConfig four = one;
        four.performance.bootstrap.threads = 4;
        const StrategyReport a = strategy_report(in, one);
        const StrategyReport b = strategy_report(in, four);
        for (Index s = 0; s < a.sections.size(); ++s)
        {
            ASSERT_EQ(a.sections[s].figures.size(), b.sections[s].figures.size());
            for (Index f = 0; f < a.sections[s].figures.size(); ++f)
            {
                EXPECT_EQ(a.sections[s].figures[f].estimate.value, b.sections[s].figures[f].estimate.value);
                EXPECT_EQ(a.sections[s].figures[f].estimate.lower, b.sections[s].figures[f].estimate.lower);
            }
        }
    }

} // namespace quantBacktest
