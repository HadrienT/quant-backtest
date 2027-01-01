// The option book of B18, lot 1 (blueprint/wp/B18-option-strategies.md,
// section 5), on a synthetic chain whose mids are Black-76 prices at one
// volatility: parity then holds exactly, the delta of every strike is known,
// and the accounting can be checked line by line.

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/hedging/option_strategy.hpp"
#include "quantBacktest/script/program.hpp"

#include "quantModeling/models/equity/sabr.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <set>

using namespace quantBacktest;

namespace
{

    constexpr Date kStart = 19'723; // 2024-01-01
    constexpr Real kVol = 0.2;
    constexpr Real kRate = 0.03;

    struct SyntheticChain
    {
        std::vector<Date> dates;
        std::vector<Real> close;
        std::vector<Real> cash_rate;
        std::vector<Real> dividend;

        std::vector<Date> qdate, qexpiry;
        std::vector<std::uint8_t> qcall;
        std::vector<Real> qstrike, qbid, qask;

        std::vector<Date> tdate, texpiry;
        std::vector<Real> tforward, tdiscount, tparity;

        std::vector<Date> sexpiry;
        std::vector<Real> svalue;

        OptionUnderlying underlying() const { return {dates, close, cash_rate, dividend}; }
        OptionChain chain() const { return {qdate, qexpiry, qcall, qstrike, qbid, qask}; }
        ExpiryTerms terms() const { return {tdate, texpiry, tforward, tdiscount, tparity}; }
        FinalSettlements settlements() const { return {sexpiry, svalue}; }

        // Removes the quotes of one contract on the given dates.
        void drop(Date expiry, bool isCall, Real strike, std::set<Date> on)
        {
            for (std::size_t r = 0; r < qdate.size(); ++r)
                if (qexpiry[r] == expiry && (qcall[r] != 0) == isCall && qstrike[r] == strike && on.contains(qdate[r]))
                    qbid[r] = qask[r] = std::nan("");
        }
    };

    // Wide enough to matter, narrow enough that every strike keeps a usable quote.
    Real halfSpread(Real price)
    {
        return std::min(0.02 + 0.01 * price, 0.4 * price);
    }

    // `days` consecutive calendar days, expiries every 30 days, strikes 70 to
    // 130 by 1, a spot that wanders around 100.
    SyntheticChain makeChain(int days = 100)
    {
        SyntheticChain m;
        const std::vector<Date> expiries{kStart + 30, kStart + 60, kStart + 90, kStart + 120, kStart + 150};
        for (int t = 0; t < days; ++t)
        {
            const Date day = kStart + t;
            const Real spot = 100.0 * (1.0 + 0.08 * std::sin(t / 9.0));
            m.dates.push_back(day);
            m.close.push_back(spot);
            m.cash_rate.push_back(kRate / 365.0);
            m.dividend.push_back(t % 7 == 3 ? 0.05 : 0.0);
            for (Date e : expiries)
            {
                if (e <= day)
                    continue;
                const Real ttm = (e - day) / 365.0;
                const Real discount = std::exp(-kRate * ttm);
                const Real forward = spot / discount;
                m.tdate.push_back(day);
                m.texpiry.push_back(e);
                m.tforward.push_back(forward);
                m.tdiscount.push_back(discount);
                for (int k = 70; k <= 130; ++k)
                {
                    const Real call = quantModeling::black76_call_price(forward, k, ttm, kVol, discount);
                    const Real put = call - discount * (forward - k);
                    for (int isCall = 0; isCall < 2; ++isCall)
                    {
                        const Real price = std::max(isCall ? call : put, 1e-9); // parity can leave -1e-15
                        m.qdate.push_back(day);
                        m.qexpiry.push_back(e);
                        m.qcall.push_back(static_cast<std::uint8_t>(isCall));
                        m.qstrike.push_back(k);
                        m.qbid.push_back(price - halfSpread(price));
                        m.qask.push_back(price + halfSpread(price));
                    }
                }
            }
        }
        // A settlement value distinct from the close, to see which one is used.
        for (Date e : expiries)
            if (e - kStart < days)
            {
                m.sexpiry.push_back(e);
                m.svalue.push_back(m.close[e - kStart] * 1.01);
            }
        return m;
    }

    OptionStrategySpec putWrite()
    {
        OptionStrategySpec s;
        s.name = "put-write";
        s.side = OptionSide::Short;
        s.is_call = false;
        s.expiry_rule = ExpiryRule::FirstAfter;
        s.expiry_days = 0.0;
        s.strike_rule = StrikeRule::AtmBelow;
        s.size_rule = SizeRule::Collateral;
        s.size_value = 1.0;
        s.half_spread_fraction = 0.5;
        return s;
    }

    OptionStrategySpec buyWrite()
    {
        OptionStrategySpec s = putWrite();
        s.name = "buy-write";
        s.is_call = true;
        s.strike_rule = StrikeRule::AtmAbove;
        s.size_rule = SizeRule::Covered;
        return s;
    }

    OptionStrategyResult runOn(const SyntheticChain &m, const OptionStrategySpec &spec)
    {
        return run_option_strategy(m.underlying(), m.chain(), m.terms(), m.settlements(), spec);
    }

    std::vector<OptionJournalEntry> entries(const OptionStrategyResult &r, OptionEvent event)
    {
        std::vector<OptionJournalEntry> out;
        for (const auto &e : r.journal)
            if (e.event == event)
                out.push_back(e);
        return out;
    }

} // namespace

TEST(OptionStrategy, EquityIsTheSumOfItsPartsEveryRun)
{
    const SyntheticChain m = makeChain();
    for (StrikeRule rule : {StrikeRule::AtmBelow, StrikeRule::Atm, StrikeRule::Moneyness})
    {
        OptionStrategySpec spec = putWrite();
        spec.strike_rule = rule;
        spec.strike_value = 0.95;
        const OptionStrategyResult r = runOn(m, spec);
        const Real parts = r.premiums + r.settlements + r.interest + r.open_value - r.costs;
        EXPECT_NEAR(r.equity.back() - spec.initial_equity, parts, 1e-6);
        // Every day: equity = cash + options at their marks.
        for (std::size_t t = 0; t < r.dates.size(); ++t)
            EXPECT_NEAR(r.equity[t], r.cash[t] + r.options_value[t], 1e-6);
        EXPECT_EQ(entries(r, OptionEvent::Settled).size(), 3u);
        EXPECT_GT(r.parity_checks, 0u);
        EXPECT_EQ(r.model_marks, 0u);
    }
}

TEST(OptionStrategy, AHeldPutSettlesToItsPayoffOnTheFinalSettlementValue)
{
    const SyntheticChain m = makeChain();
    const OptionStrategyResult r = runOn(m, putWrite());
    const auto settled = entries(r, OptionEvent::Settled);
    ASSERT_FALSE(settled.empty());
    for (const auto &e : settled)
    {
        const auto it = std::find(m.sexpiry.begin(), m.sexpiry.end(), e.expiry);
        ASSERT_NE(it, m.sexpiry.end());
        const Real level = m.svalue[it - m.sexpiry.begin()];
        EXPECT_DOUBLE_EQ(e.price, std::max(e.strike - level, 0.0));
        EXPECT_EQ(e.date, e.expiry);
        EXPECT_LT(e.quantity, 0.0);
    }

    // PM settlement uses the close instead.
    OptionStrategySpec pm = putWrite();
    pm.settlement = OptionSettlement::CashPm;
    for (const auto &e : entries(runOn(m, pm), OptionEvent::Settled))
        EXPECT_DOUBLE_EQ(e.price, std::max(e.strike - m.close[e.date - kStart], 0.0));
}

TEST(OptionStrategy, FillsPayTheDeclaredFractionOfTheHalfSpread)
{
    const SyntheticChain m = makeChain(40);
    OptionStrategySpec spec = putWrite();
    spec.half_spread_fraction = 0.25;
    const OptionStrategyResult r = runOn(m, spec);
    const auto opened = entries(r, OptionEvent::Opened);
    ASSERT_FALSE(opened.empty());
    for (const auto &e : opened)
    {
        const Real half = halfSpread(e.mid);
        EXPECT_NEAR(e.price, e.mid - 0.25 * half, 1e-12); // a sale
        EXPECT_NEAR(e.cost, -e.quantity * spec.multiplier * 0.25 * half, 1e-9);
    }
}

TEST(OptionStrategy, CollateralSizingKeepsTheStrikeNotionalInCash)
{
    const SyntheticChain m = makeChain(40);
    const OptionStrategySpec spec = putWrite();
    const OptionStrategyResult r = runOn(m, spec);
    const auto first = entries(r, OptionEvent::Opened).front();
    EXPECT_EQ(first.quantity, -std::floor(spec.initial_equity / (first.strike * spec.multiplier)));
    for (std::size_t t = 0; t < r.dates.size(); ++t)
        EXPECT_GE(r.cash[t], r.collateral[t]);
}

TEST(OptionStrategy, AtmBelowTakesTheHighestStrikeAtMostTheClose)
{
    const SyntheticChain m = makeChain(40);
    const auto first = entries(runOn(m, putWrite()), OptionEvent::Opened).front();
    EXPECT_EQ(first.strike, std::floor(m.close[0]));
    EXPECT_EQ(first.expiry, kStart + 30);
}

TEST(OptionStrategy, TheDeltaRuleTakesTheNearestDeltaWithinItsTolerance)
{
    const SyntheticChain m = makeChain(40);
    OptionStrategySpec spec = putWrite();
    spec.strike_rule = StrikeRule::Delta;
    spec.strike_value = -0.25;
    spec.delta_within = 0.05;
    spec.size_rule = SizeRule::Contracts;
    spec.size_value = 10.0;
    const auto first = entries(runOn(m, spec), OptionEvent::Opened).front();
    EXPECT_NEAR(first.delta, -0.25, 0.05);
    // The neighbouring strikes are farther from the target.
    const Real ttm = 30.0 / 365.0;
    const Real discount = std::exp(-kRate * ttm);
    const Real forward = m.close[0] / discount;
    auto delta = [&](Real k)
    {
        const Real d1 = (std::log(forward / k) + 0.5 * kVol * kVol * ttm) / (kVol * std::sqrt(ttm));
        return discount * (0.5 * std::erfc(-d1 / std::sqrt(2.0)) - 1.0) * forward / m.close[0];
    };
    EXPECT_NEAR(first.delta, delta(first.strike), 1e-6);
    EXPECT_LE(std::abs(first.delta + 0.25), std::abs(delta(first.strike - 1) + 0.25));
    EXPECT_LE(std::abs(first.delta + 0.25), std::abs(delta(first.strike + 1) + 0.25));

    spec.delta_within = 1e-6;
    EXPECT_THROW(runOn(m, spec), Error);
}

TEST(OptionStrategy, AMissingQuoteIsMarkedByTheModelWithinItsAgeLimit)
{
    SyntheticChain m = makeChain(40);
    const auto first = entries(runOn(m, putWrite()), OptionEvent::Opened).front();
    m.drop(first.expiry, false, first.strike, {kStart + 3, kStart + 4});
    const OptionStrategyResult r = runOn(m, putWrite());
    EXPECT_EQ(r.model_marks, 2u);
    EXPECT_EQ(r.oldest_model_mark, 2u);
    // The model mark at the last implied volatility, which is the chain's own:
    // the value of the book is unchanged by the missing quote.
    const OptionStrategyResult full = runOn(makeChain(40), putWrite());
    EXPECT_NEAR(r.options_value[4], full.options_value[4], 1e-6 * std::abs(full.options_value[4]));

    SyntheticChain stale = makeChain(40);
    std::set<Date> week;
    for (int t = 3; t <= 8; ++t)
        week.insert(kStart + t);
    stale.drop(first.expiry, false, first.strike, week);
    try
    {
        runOn(stale, putWrite());
        FAIL() << "a mark older than the limit must stop the run";
    }
    catch (const Error &e)
    {
        EXPECT_NE(std::string(e.what()).find("declared limit of 5"), std::string::npos) << e.what();
    }
}

// A day whose data cannot be used (section 5.11 of the work package): the run
// goes on, trades nothing on it and lists it.
namespace
{
    // Moves the quotes of the call of a contract off parity on the given dates.
    void breakParity(SyntheticChain &m, Date expiry, Real strike, std::set<Date> on)
    {
        for (std::size_t r = 0; r < m.qdate.size(); ++r)
            if (on.contains(m.qdate[r]) && m.qexpiry[r] == expiry && m.qstrike[r] == strike && m.qcall[r] == 1)
            {
                m.qbid[r] += 1.0;
                m.qask[r] += 1.0;
            }
    }

    // Removes the forward and discount of an expiry on the given dates.
    void dropTerms(SyntheticChain &m, Date expiry, std::set<Date> on)
    {
        for (std::size_t r = 0; r < m.tdate.size(); ++r)
            if (m.texpiry[r] == expiry && on.contains(m.tdate[r]))
                m.tforward[r] = m.tdiscount[r] = std::nan("");
    }

    // Moves the forward of an expiry off every one of its quotes.
    void shiftForward(SyntheticChain &m, Date expiry, std::set<Date> on)
    {
        for (std::size_t r = 0; r < m.tdate.size(); ++r)
            if (m.texpiry[r] == expiry && on.contains(m.tdate[r]))
                m.tforward[r] *= 0.8;
    }

    void swapQuotes(SyntheticChain &m, Date expiry, bool call, Real strike, Date on)
    {
        for (std::size_t r = 0; r < m.qdate.size(); ++r)
            if (m.qdate[r] == on && m.qexpiry[r] == expiry && m.qstrike[r] == strike && (m.qcall[r] == 1) == call)
                std::swap(m.qbid[r], m.qask[r]);
    }

    OptionStrategySpec rollEveryTen()
    {
        OptionStrategySpec spec = putWrite();
        spec.roll_rule = RollRule::EveryTradingDays;
        spec.roll_every = 10;
        spec.expiry_rule = ExpiryRule::Nearest;
        spec.expiry_days = 40.0;
        return spec;
    }

    void expectParts(const OptionStrategyResult &r)
    {
        const Real parts = r.premiums + r.settlements + r.interest + r.open_value - r.costs;
        EXPECT_NEAR(r.equity.back() - 1'000'000.0, parts, 1e-6);
    }

    // The first put is held on these days.
    const std::set<Date> kTwoDays{kStart + 5, kStart + 6};

} // namespace

TEST(OptionStrategy, AQuoteBeyondParityIsMarkedByTheModelAndListed)
{
    const OptionStrategyResult clean = runOn(makeChain(), putWrite());
    EXPECT_TRUE(clean.unusable_days.empty());
    const auto first = entries(clean, OptionEvent::Opened).front();

    SyntheticChain m = makeChain();
    breakParity(m, first.expiry, first.strike, kTwoDays);
    const OptionStrategyResult r = runOn(m, putWrite());
    ASSERT_EQ(r.unusable_days.size(), 2u);
    for (std::size_t i = 0; i < 2; ++i)
    {
        const UnusableDay &u = r.unusable_days[i];
        EXPECT_EQ(u.date, kStart + 5 + static_cast<Date>(i));
        EXPECT_EQ(u.expiry, first.expiry);
        EXPECT_EQ(u.reason, UnusableReason::ParityGap);
        EXPECT_EQ(u.action, UnusableAction::MarkedByModel);
        EXPECT_NE(u.detail.find("put-call parity fails on 2024-01-0"), std::string::npos) << u.detail;
    }
    EXPECT_EQ(r.model_marks, 2u);
    EXPECT_EQ(r.oldest_model_mark, 2u);
    // One volatility everywhere: the model finds the right mark, and the rest of
    // the run is the clean one.
    for (std::size_t t = 0; t < r.equity.size(); ++t)
        EXPECT_NEAR(r.equity[t], clean.equity[t], 1e-6 * 1e6);
    EXPECT_EQ(r.journal.size(), clean.journal.size());
    expectParts(r);
}

TEST(OptionStrategy, WithoutAForwardTheMarkIsTheMidThenTheModelOnTheIndex)
{
    const OptionStrategyResult clean = runOn(makeChain(), putWrite());
    const auto first = entries(clean, OptionEvent::Opened).front();

    SyntheticChain m = makeChain();
    dropTerms(m, first.expiry, kTwoDays);
    m.drop(first.expiry, false, first.strike, {kStart + 6});
    const OptionStrategyResult r = runOn(m, putWrite());
    ASSERT_EQ(r.unusable_days.size(), 2u);
    EXPECT_EQ(r.unusable_days[0].reason, UnusableReason::NoTerms);
    EXPECT_EQ(r.unusable_days[0].action, UnusableAction::MarkedAtMid);
    EXPECT_EQ(r.unusable_days[1].reason, UnusableReason::NoTerms);
    EXPECT_EQ(r.unusable_days[1].action, UnusableAction::MarkedOnIndex);
    EXPECT_EQ(r.index_marks, 1u);
    EXPECT_EQ(r.carried_marks, 0u);
    EXPECT_EQ(r.model_marks, 0u);
    EXPECT_DOUBLE_EQ(r.options_value[5], clean.options_value[5]);
    // One volatility and one rate everywhere: only the ratio of the forward to
    // the close is two days old.
    EXPECT_NEAR(r.options_value[6], clean.options_value[6], 0.01 * std::abs(clean.options_value[6]));
    EXPECT_DOUBLE_EQ(r.equity.back(), clean.equity.back());
    expectParts(r);
}

TEST(OptionStrategy, ACrashWithoutAnyQuoteIsNotHidden)
{
    const auto first = entries(runOn(makeChain(), putWrite()), OptionEvent::Opened).front();
    SyntheticChain m = makeChain();
    dropTerms(m, first.expiry, {kStart + 5});
    m.drop(first.expiry, false, first.strike, {kStart + 5});
    const OptionStrategyResult calm = runOn(m, putWrite());
    m.close[5] *= 0.9;
    const OptionStrategyResult crash = runOn(m, putWrite());
    EXPECT_EQ(crash.index_marks, 1u);
    EXPECT_LT(crash.equity[5], calm.equity[5] - 0.05 * 1'000'000.0);
    EXPECT_DOUBLE_EQ(crash.equity[6], calm.equity[6]);

    // Without a close there is nothing to follow: the last mark stands.
    m.close[5] = std::nan("");
    const OptionStrategyResult blind = runOn(m, putWrite());
    EXPECT_EQ(blind.carried_marks, 1u);
    EXPECT_DOUBLE_EQ(blind.options_value[5], blind.options_value[4]);
    EXPECT_EQ(blind.unusable_days[0].action, UnusableAction::MarkCarried);
}

TEST(OptionStrategy, AMarkOnTheIndexHasTheAgeLimitOfAModelMark)
{
    const auto first = entries(runOn(makeChain(40), putWrite()), OptionEvent::Opened).front();
    std::set<Date> days;
    for (int t = 3; t <= 7; ++t)
        days.insert(kStart + t);
    SyntheticChain m = makeChain(40);
    dropTerms(m, first.expiry, days);
    m.drop(first.expiry, false, first.strike, days);
    EXPECT_EQ(runOn(m, putWrite()).index_marks, 5u);

    days.insert(kStart + 8);
    dropTerms(m, first.expiry, days);
    m.drop(first.expiry, false, first.strike, days);
    try
    {
        runOn(m, putWrite());
        FAIL() << "a mark without a quote beyond the limit must stop the run";
    }
    catch (const Error &e)
    {
        const std::string what = e.what();
        EXPECT_NE(what.find("declared limit of 5"), std::string::npos) << what;
        EXPECT_NE(what.find("no forward and discount for the expiry"), std::string::npos) << what;
    }
}

TEST(OptionStrategy, AnOpeningWaitsForUsableData)
{
    // One case per obstacle, each on the first day of the run.
    for (UnusableReason reason : {UnusableReason::NoTerms, UnusableReason::NoQuote, UnusableReason::ParityGap,
                                  UnusableReason::BadForward, UnusableReason::NoClose})
    {
        SyntheticChain m = makeChain();
        const auto first = entries(runOn(m, putWrite()), OptionEvent::Opened).front();
        switch (reason)
        {
            case UnusableReason::NoTerms:
                dropTerms(m, first.expiry, {kStart});
                break;
            case UnusableReason::NoQuote:
                for (std::size_t r = 0; r < m.qdate.size(); ++r)
                    if (m.qdate[r] == kStart)
                        m.qbid[r] = m.qask[r] = std::nan("");
                break;
            case UnusableReason::ParityGap:
                breakParity(m, first.expiry, first.strike, {kStart});
                break;
            case UnusableReason::BadForward:
                shiftForward(m, first.expiry, {kStart});
                break;
            case UnusableReason::NoClose:
                m.close[0] = std::nan("");
                break;
        }
        const OptionStrategyResult r = runOn(m, putWrite());
        ASSERT_EQ(r.unusable_days.size(), 1u) << unusable_reason_name(reason);
        EXPECT_EQ(r.unusable_days[0].date, kStart);
        EXPECT_EQ(r.unusable_days[0].reason, reason);
        EXPECT_EQ(r.unusable_days[0].action, UnusableAction::OpeningPostponed);
        EXPECT_FALSE(r.unusable_days[0].detail.empty());
        EXPECT_DOUBLE_EQ(r.equity[0], 1'000'000.0);
        EXPECT_EQ(entries(r, OptionEvent::Opened).front().date, kStart + 1);
        expectParts(r);
    }
}

TEST(OptionStrategy, AnOpeningDoesNotWaitBeyondTheLimit)
{
    SyntheticChain m = makeChain();
    const auto first = entries(runOn(m, putWrite()), OptionEvent::Opened).front();
    std::set<Date> days;
    for (int t = 0; t < 5; ++t)
        days.insert(kStart + t);
    dropTerms(m, first.expiry, days);
    const OptionStrategyResult r = runOn(m, putWrite());
    EXPECT_EQ(r.unusable_days.size(), 5u);
    EXPECT_EQ(entries(r, OptionEvent::Opened).front().date, kStart + 5);

    dropTerms(m, first.expiry, {kStart + 5});
    try
    {
        runOn(m, putWrite());
        FAIL() << "an opening that waits beyond the limit must stop the run";
    }
    catch (const Error &e)
    {
        EXPECT_NE(std::string(e.what()).find("no position could be opened for 6 trading days on 2024-01-06"), std::string::npos) << e.what();
    }
}

TEST(OptionStrategy, ASaleBackWaitsForAQuoteWithinParity)
{
    OptionStrategySpec spec = putWrite();
    spec.roll_rule = RollRule::EveryTradingDays;
    spec.roll_every = 10;
    spec.expiry_rule = ExpiryRule::Nearest;
    spec.expiry_days = 30.0;
    SyntheticChain m = makeChain(40);
    const auto first = entries(runOn(m, spec), OptionEvent::Opened).front();
    breakParity(m, first.expiry, first.strike, {kStart + 10});
    const OptionStrategyResult r = runOn(m, spec);
    ASSERT_EQ(r.unusable_days.size(), 2u);
    EXPECT_EQ(r.unusable_days[0].action, UnusableAction::MarkedByModel);
    EXPECT_EQ(r.unusable_days[1].action, UnusableAction::ClosingPostponed);
    EXPECT_EQ(r.unusable_days[1].reason, UnusableReason::ParityGap);
    EXPECT_EQ(entries(r, OptionEvent::Closed).front().date, kStart + 11);
    expectParts(r);
}

TEST(OptionStrategy, ACrossedQuoteIsNotUsableAndIsCounted)
{
    const OptionStrategyResult clean = runOn(makeChain(), putWrite());
    const auto first = entries(clean, OptionEvent::Opened).front();
    SyntheticChain m = makeChain();
    for (std::size_t r = 0; r < m.qdate.size(); ++r)
    {
        // A contract nobody looks at, then the held one on another day.
        const bool other = m.qdate[r] == kStart + 2 && m.qexpiry[r] == kStart + 60 && m.qstrike[r] == 70 && m.qcall[r] == 1;
        const bool held = m.qdate[r] == kStart + 5 && m.qexpiry[r] == first.expiry && m.qstrike[r] == first.strike && m.qcall[r] == 0;
        if (other || held)
            std::swap(m.qbid[r], m.qask[r]);
    }
    const OptionStrategyResult r = runOn(m, putWrite());
    EXPECT_EQ(r.crossed_quotes, 2u);
    EXPECT_EQ(r.model_marks, 1u);
    EXPECT_NEAR(r.options_value[5], clean.options_value[5], 1e-6 * std::abs(clean.options_value[5]));
    EXPECT_DOUBLE_EQ(r.equity.back(), clean.equity.back());
    // The held one is listed; the other is only counted.
    ASSERT_EQ(r.unusable_days.size(), 1u);
    EXPECT_EQ(r.unusable_days[0].date, kStart + 5);
    EXPECT_EQ(r.unusable_days[0].action, UnusableAction::MarkedByModel);
    EXPECT_NE(r.unusable_days[0].detail.find("a crossed quote"), std::string::npos) << r.unusable_days[0].detail;
}

TEST(OptionStrategy, ACrossedQuoteDoesNotSendTheOpeningToAnotherContract)
{
    const auto first = entries(runOn(makeChain(), putWrite()), OptionEvent::Opened).front();
    SyntheticChain m = makeChain();
    swapQuotes(m, first.expiry, false, first.strike, kStart);
    const OptionStrategyResult r = runOn(m, putWrite());
    ASSERT_EQ(r.unusable_days.size(), 1u);
    EXPECT_EQ(r.unusable_days[0].reason, UnusableReason::NoQuote);
    EXPECT_EQ(r.unusable_days[0].action, UnusableAction::OpeningPostponed);
    EXPECT_EQ(entries(r, OptionEvent::Opened).front().date, kStart + 1);
}

TEST(OptionStrategy, AForwardOffMostStrikesIsTheSuspectNotTheQuote)
{
    const OptionStrategyResult clean = runOn(makeChain(), putWrite());
    SyntheticChain m = makeChain();
    shiftForward(m, entries(clean, OptionEvent::Opened).front().expiry, {kStart + 5});
    const OptionStrategyResult r = runOn(m, putWrite());
    ASSERT_EQ(r.unusable_days.size(), 1u);
    EXPECT_EQ(r.unusable_days[0].reason, UnusableReason::BadForward);
    EXPECT_EQ(r.unusable_days[0].action, UnusableAction::MarkedAtMid);
    for (std::size_t t = 0; t < r.equity.size(); ++t)
        EXPECT_DOUBLE_EQ(r.equity[t], clean.equity[t]);
}

TEST(OptionStrategy, MissingClosesDoNotCountInTheWait)
{
    // A run without any close for longer than the limit has always gone on.
    SyntheticChain m = makeChain();
    for (int t = 0; t < 7; ++t)
        m.close[t] = std::nan("");
    const OptionStrategyResult r = runOn(m, putWrite());
    EXPECT_EQ(r.unusable_days.size(), 7u);
    EXPECT_EQ(entries(r, OptionEvent::Opened).front().date, kStart + 7);
}

TEST(OptionStrategy, ARenewalWaitsWithBothItsLegsAndWithinTheLimit)
{
    const OptionStrategySpec spec = rollEveryTen();
    const OptionStrategyResult clean = runOn(makeChain(), spec);
    const auto opened = entries(clean, OptionEvent::Opened);
    ASSERT_GT(opened.size(), 1u);
    ASSERT_EQ(opened[1].date, kStart + 10);

    // The next contract has no forward: the held one is not sold either.
    ASSERT_NE(opened[0].expiry, opened[1].expiry);
    SyntheticChain next = makeChain();
    dropTerms(next, opened[1].expiry, {kStart + 10});
    const OptionStrategyResult r = runOn(next, spec);
    EXPECT_EQ(entries(r, OptionEvent::Closed).front().date, kStart + 11);
    EXPECT_EQ(entries(r, OptionEvent::Opened)[1].date, kStart + 11);
    ASSERT_EQ(r.unusable_days.size(), 1u);
    EXPECT_EQ(r.unusable_days[0].action, UnusableAction::ClosingPostponed);
    expectParts(r);

    // The held one has quotes but no forward: it cannot wait to its expiry.
    std::set<Date> days;
    for (int t = 5; t <= 15; ++t)
        days.insert(kStart + t);
    SyntheticChain held = makeChain();
    dropTerms(held, opened[0].expiry, days);
    try
    {
        runOn(held, spec);
        FAIL() << "a renewal that waits beyond the limit must stop the run";
    }
    catch (const Error &e)
    {
        EXPECT_NE(std::string(e.what()).find("could not be renewed for 6 trading days"), std::string::npos) << e.what();
    }
}

TEST(OptionStrategy, AVolatilityOlderThanTheLimitGivesNoMark)
{
    // Marked at the mid without a forward for ten days, then without a quote: the
    // volatility is that of the day before, the last mark is yesterday's.
    const auto first = entries(runOn(makeChain(), putWrite()), OptionEvent::Opened).front();
    std::set<Date> days;
    for (int t = 5; t < 15; ++t)
        days.insert(kStart + t);
    SyntheticChain m = makeChain();
    dropTerms(m, first.expiry, days);
    m.drop(first.expiry, false, first.strike, {kStart + 15});
    const OptionStrategyResult r = runOn(m, putWrite());
    EXPECT_EQ(r.model_marks, 0u);
    EXPECT_EQ(r.carried_marks, 1u);
    EXPECT_EQ(r.oldest_model_mark, 1u);
    EXPECT_EQ(r.unusable_days.back().action, UnusableAction::MarkCarried);
}

TEST(OptionStrategy, RollingEveryNDaysSellsBackFirst)
{
    const SyntheticChain m = makeChain(40);
    OptionStrategySpec spec = putWrite();
    spec.roll_rule = RollRule::EveryTradingDays;
    spec.roll_every = 10;
    spec.expiry_rule = ExpiryRule::Nearest;
    spec.expiry_days = 30.0;
    const OptionStrategyResult r = runOn(m, spec);
    const auto closed = entries(r, OptionEvent::Closed);
    ASSERT_EQ(closed.size(), 3u);
    for (const auto &e : closed)
    {
        EXPECT_GT(e.quantity, 0.0); // bought back
        EXPECT_NEAR(e.price, e.mid + 0.5 * halfSpread(e.mid), 1e-12);
    }
    EXPECT_NEAR(r.equity.back() - spec.initial_equity, r.premiums + r.settlements + r.interest + r.open_value - r.costs, 1e-6);
}

TEST(OptionStrategy, AChoiceAtTheEdgeOfTheFilteredChainIsRefused)
{
    SyntheticChain m = makeChain(40);
    OptionStrategySpec spec = putWrite();
    spec.max_abs_log_moneyness = 0.3;
    EXPECT_NO_THROW(runOn(m, spec));
    spec.strike_rule = StrikeRule::Moneyness;
    spec.strike_value = 0.5; // below every strike given
    EXPECT_THROW(runOn(m, spec), Error);

    // On the first day the 30- and 60-day expiries are both 15 days from a
    // 45-day target; the tie goes to the later one, 15 days off.
    OptionStrategySpec far = putWrite();
    far.expiry_rule = ExpiryRule::Nearest;
    far.expiry_days = 45.0;
    far.max_expiry_days = 61.0; // the edge is 16 days from the target: nothing nearer was left out
    EXPECT_NO_THROW(runOn(m, far));
    far.max_expiry_days = 50.0; // the edge is 5 days away: an expiry at 48 days could have been filtered out
    EXPECT_THROW(runOn(m, far), Error);
}

TEST(OptionStrategy, TheSpecificationHasNoSilentDefault)
{
    const SyntheticChain m = makeChain(40);
    OptionStrategySpec noFill = putWrite();
    noFill.half_spread_fraction = std::nan("");
    EXPECT_THROW(runOn(m, noFill), Error);

    OptionStrategySpec shortCall = putWrite();
    shortCall.is_call = true;
    shortCall.size_rule = SizeRule::Contracts;
    EXPECT_THROW(runOn(m, shortCall), Error);

    OptionStrategySpec longCollateral = putWrite();
    longCollateral.side = OptionSide::Long;
    EXPECT_THROW(runOn(m, longCollateral), Error);
}

TEST(OptionStrategy, AQuoteOffTheCalendarIsAnError)
{
    SyntheticChain m = makeChain(40);
    m.dates.erase(m.dates.begin() + 10);
    m.close.erase(m.close.begin() + 10);
    m.cash_rate.erase(m.cash_rate.begin() + 10);
    m.dividend.erase(m.dividend.begin() + 10);
    EXPECT_THROW(runOn(m, putWrite()), Error);
}

TEST(OptionStrategy, ALongCallPaysItsPremiumAndKeepsItsValue)
{
    const SyntheticChain m = makeChain();
    OptionStrategySpec spec = putWrite();
    spec.side = OptionSide::Long;
    spec.is_call = true;
    spec.strike_rule = StrikeRule::AtmAbove;
    spec.size_rule = SizeRule::Notional;
    const OptionStrategyResult r = runOn(m, spec);
    const auto first = entries(r, OptionEvent::Opened).front();
    EXPECT_GT(first.quantity, 0.0);
    EXPECT_GE(first.strike, m.close[0]);
    EXPECT_NEAR(first.price, first.mid + 0.5 * halfSpread(first.mid), 1e-12);
    EXPECT_LT(r.premiums, 0.0);
    EXPECT_NEAR(r.equity.back() - spec.initial_equity, r.premiums + r.settlements + r.interest + r.open_value - r.costs, 1e-6);
}

TEST(OptionStrategy, ACoveredCallAddsUpAndHoldsTheUnderlyingItIsWrittenOn)
{
    const SyntheticChain m = makeChain();
    const OptionStrategySpec spec = buyWrite();
    const OptionStrategyResult r = runOn(m, spec);
    const Real parts = r.premiums + r.settlements + r.interest + r.open_value + r.underlying_moves + r.dividends - r.costs;
    EXPECT_NEAR(r.equity.back() - spec.initial_equity, parts, 1e-6);
    EXPECT_GT(r.dividends, 0.0);
    Real contracts = 0.0;
    Real units = 0.0;
    std::size_t line = 0;
    for (std::size_t t = 0; t < r.dates.size(); ++t)
    {
        for (; line < r.journal.size() && r.journal[line].date == r.dates[t]; ++line)
        {
            const OptionJournalEntry &e = r.journal[line];
            if (e.event == OptionEvent::UnderlyingTraded)
            {
                units += e.quantity;
                EXPECT_DOUBLE_EQ(e.price, m.close[t]);
            }
            else
                contracts = e.event == OptionEvent::Settled ? 0.0 : contracts + e.quantity;
        }
        // Every call has its units of the underlying, and nothing is borrowed.
        EXPECT_DOUBLE_EQ(units, -contracts * spec.multiplier);
        EXPECT_DOUBLE_EQ(r.underlying_quantity[t], units);
        EXPECT_NEAR(r.equity[t], r.cash[t] + r.options_value[t] + r.underlying_value[t], 1e-6);
        EXPECT_GE(r.cash[t], -1e-6);
        EXPECT_EQ(r.collateral[t], 0.0);
    }
    const auto first = entries(r, OptionEvent::Opened).front();
    EXPECT_EQ(first.strike, std::ceil(m.close[0]));
    EXPECT_EQ(first.quantity, -std::floor(spec.initial_equity / ((m.close[0] - first.price) * spec.multiplier)));
}

// Between two renewals and without dividends, one unit of the covered portfolio
// is S - C (Cboe BuyWrite Indices Methodology, section 3.1.1).
TEST(OptionStrategy, ACoveredCallReturnsWhatTheCboeFormulaSays)
{
    SyntheticChain m = makeChain(30);
    m.dividend.assign(m.dates.size(), 0.0);
    m.cash_rate.clear();
    OptionStrategySpec spec = buyWrite();
    spec.half_spread_fraction = 0.0;
    spec.initial_equity = 1e12; // whole contracts no longer show
    const OptionStrategyResult r = runOn(m, spec);
    const Real units = r.underlying_quantity[0];
    for (std::size_t t = 1; t < r.dates.size(); ++t)
    {
        const Real now = m.close[t] + r.options_value[t] / units;
        const Real before = m.close[t - 1] + r.options_value[t - 1] / units;
        EXPECT_NEAR(r.equity[t] / r.equity[t - 1], now / before, 1e-7);
    }
}

// European put-call parity: S - C(K) = D K - P(K) without dividends. A covered
// call and a put on the same strike whose premium is reinvested are then the
// same portfolio, up to whole contracts.
TEST(OptionStrategy, ACoveredCallIsAPutWriteOnTheSameStrike)
{
    SyntheticChain m = makeChain(30);
    m.dividend.assign(m.dates.size(), 0.0);
    // The rate the discounts of the chain compound at.
    m.cash_rate.assign(m.dates.size(), std::exp(kRate / 365.0) - 1.0);
    OptionStrategySpec call = buyWrite();
    call.half_spread_fraction = 0.0;
    call.initial_equity = 1e12;
    OptionStrategySpec put = call;
    put.is_call = false;
    put.size_rule = SizeRule::CollateralWithPremium;
    const OptionStrategyResult a = runOn(m, call);
    const OptionStrategyResult b = runOn(m, put);
    EXPECT_EQ(entries(a, OptionEvent::Opened).front().strike, entries(b, OptionEvent::Opened).front().strike);
    for (std::size_t t = 0; t < a.dates.size(); ++t)
        EXPECT_NEAR(a.equity[t] / b.equity[t], 1.0, 1e-7);
}

TEST(OptionStrategy, ThePremiumAndTheInterestCompleteTheCollateral)
{
    const SyntheticChain m = makeChain(40);
    OptionStrategySpec spec = putWrite();
    spec.size_rule = SizeRule::CollateralWithPremium;
    const OptionStrategyResult r = runOn(m, spec);
    const auto first = entries(r, OptionEvent::Opened).front();
    const Real discount = std::exp(-kRate * 30.0 / 365.0);
    EXPECT_EQ(first.quantity, -std::floor(spec.initial_equity / ((first.strike * discount - first.price) * spec.multiplier)));
    // More puts than on the equity alone; the cash of the day is worth the strike at the expiry.
    EXPECT_LT(first.quantity, entries(runOn(m, putWrite()), OptionEvent::Opened).front().quantity);
    EXPECT_GE(r.cash[0], discount * r.collateral[0]);
    EXPECT_LT(r.cash[0], discount * (r.collateral[0] + first.strike * spec.multiplier));
}

TEST(OptionStrategy, ACoveredCallNeedsTheDividendsAndACloseEveryDay)
{
    SyntheticChain m = makeChain(40);
    SyntheticChain noDividend = m;
    noDividend.dividend.clear();
    EXPECT_THROW(runOn(noDividend, buyWrite()), Error);
    EXPECT_NO_THROW(runOn(noDividend, putWrite()));
    SyntheticChain negative = m;
    negative.dividend[5] = -0.1;
    EXPECT_THROW(runOn(negative, buyWrite()), Error);
    m.close[5] = std::nan("");
    EXPECT_THROW(runOn(m, buyWrite()), Error);

    OptionStrategySpec coveredPut = buyWrite();
    coveredPut.is_call = false;
    EXPECT_THROW(runOn(makeChain(40), coveredPut), Error);
    OptionStrategySpec leveraged = buyWrite();
    leveraged.size_value = 1.5;
    EXPECT_THROW(runOn(makeChain(40), leveraged), Error);
}

// The calls expired and the next opening waits: the underlying stays, with its
// moves and its dividends, and is adjusted when the calls are written.
TEST(OptionStrategy, ACoveredCallKeepsItsUnderlyingWhileAnOpeningWaits)
{
    SyntheticChain m = makeChain();
    const auto renewal = entries(runOn(m, buyWrite()), OptionEvent::Opened).at(1);
    dropTerms(m, renewal.expiry, {renewal.date});
    const OptionStrategyResult r = runOn(m, buyWrite());
    ASSERT_EQ(r.unusable_days.size(), 1u);
    EXPECT_EQ(r.unusable_days[0].action, UnusableAction::OpeningPostponed);
    const std::size_t t = static_cast<std::size_t>(std::find(r.dates.begin(), r.dates.end(), renewal.date) - r.dates.begin());
    EXPECT_EQ(r.options_value[t], 0.0);
    EXPECT_GT(r.underlying_quantity[t], 0.0);
    EXPECT_EQ(r.underlying_quantity[t], r.underlying_quantity[t - 1]);
    const auto opened = entries(r, OptionEvent::Opened);
    EXPECT_EQ(opened.at(1).date, r.dates[t + 1]);
    EXPECT_DOUBLE_EQ(r.underlying_quantity[t + 1], -opened.at(1).quantity * buyWrite().multiplier);
    EXPECT_NEAR(r.equity.back() - buyWrite().initial_equity,
                r.premiums + r.settlements + r.interest + r.open_value + r.underlying_moves + r.dividends - r.costs, 1e-6);
}

TEST(OptionStrategy, ARollBeforeExpiryKeepsTheCallsCovered)
{
    const SyntheticChain m = makeChain(40);
    OptionStrategySpec spec = buyWrite();
    spec.roll_rule = RollRule::EveryTradingDays;
    spec.roll_every = 10;
    spec.expiry_rule = ExpiryRule::Nearest;
    spec.expiry_days = 30.0;
    const OptionStrategyResult r = runOn(m, spec);
    EXPECT_EQ(entries(r, OptionEvent::Closed).size(), 3u);
    EXPECT_NEAR(r.equity.back() - spec.initial_equity,
                r.premiums + r.settlements + r.interest + r.open_value + r.underlying_moves + r.dividends - r.costs, 1e-6);
    EXPECT_DOUBLE_EQ(r.underlying_quantity.back(), -entries(r, OptionEvent::Opened).back().quantity * spec.multiplier);
}

// Calls on a stock (ADR-034). Delivering the shares at K and buying as many back
// at the same close S costs S - K a share: what the cash settlement pays.
TEST(OptionStrategy, SharesDeliveredAtTheStrikeAndBoughtBackAreACashSettlement)
{
    SyntheticChain m = makeChain();
    m.dividend.assign(m.dates.size(), 0.0);
    OptionStrategySpec cash = buyWrite();
    cash.settlement = OptionSettlement::CashPm;
    OptionStrategySpec delivery = buyWrite();
    delivery.settlement = OptionSettlement::Physical;
    const OptionStrategyResult a = runOn(m, cash);
    const OptionStrategyResult b = runOn(m, delivery);
    for (std::size_t t = 0; t < a.dates.size(); ++t)
        EXPECT_NEAR(a.equity[t], b.equity[t], 1e-6);
    const auto assigned = entries(b, OptionEvent::Assigned);
    ASSERT_FALSE(assigned.empty());
    EXPECT_EQ(assigned.size() + entries(b, OptionEvent::Settled).size(), entries(a, OptionEvent::Settled).size());
    for (const auto &e : entries(b, OptionEvent::Settled))
        EXPECT_EQ(e.price, 0.0); // the others expire worthless
    for (std::size_t i = 0; i < b.journal.size(); ++i)
        if (b.journal[i].event == OptionEvent::Assigned)
        {
            const OptionJournalEntry &out = b.journal.at(i + 1);
            EXPECT_EQ(out.event, OptionEvent::UnderlyingTraded);
            EXPECT_EQ(out.quantity, b.journal[i].quantity * delivery.multiplier);
            EXPECT_EQ(out.price, b.journal[i].strike);
        }
    EXPECT_NE(b.conventions.find("settled by delivery of the shares"), std::string::npos);
}

// The rule at its threshold: D > P + K (1 - DF), P the put of the strike.
TEST(OptionStrategy, ACallIsAssignedBeforeADividendWorthMoreThanItsTimeValue)
{
    SyntheticChain m = makeChain();
    m.dividend.assign(m.dates.size(), 0.0);
    OptionStrategySpec spec = buyWrite();
    spec.settlement = OptionSettlement::Physical;
    const auto first = entries(runOn(m, spec), OptionEvent::Opened).front();
    const std::size_t t = 14; // the spot is near its high, the call well in the money
    ASSERT_GT(m.close[t], first.strike);
    const Real ttm = (first.expiry - m.dates[t]) / 365.0;
    const Real discount = std::exp(-kRate * ttm);
    const Real call = quantModeling::black76_call_price(m.close[t] / discount, first.strike, ttm, kVol, discount);
    const Real threshold = call - (m.close[t] - first.strike); // P + K (1 - DF), by parity

    m.dividend[t + 1] = threshold * 0.99;
    const OptionStrategyResult kept = runOn(m, spec);
    EXPECT_TRUE(entries(kept, OptionEvent::AssignedEarly).empty());
    EXPECT_GT(kept.dividends, 0.0);

    m.dividend[t + 1] = threshold * 1.01;
    const OptionStrategyResult r = runOn(m, spec);
    const auto early = entries(r, OptionEvent::AssignedEarly);
    ASSERT_EQ(early.size(), 1u);
    EXPECT_EQ(early[0].date, m.dates[t]);
    EXPECT_DOUBLE_EQ(early[0].price, m.close[t] - first.strike);
    // The shares are gone before the ex-date, so is the dividend; the next
    // call is written on the following close.
    EXPECT_EQ(r.underlying_quantity[t], 0.0);
    EXPECT_EQ(r.options_value[t], 0.0);
    EXPECT_EQ(r.dividends, 0.0);
    EXPECT_EQ(entries(r, OptionEvent::Opened).at(1).date, m.dates[t + 1]);
    EXPECT_GT(r.underlying_quantity[t + 1], 0.0);
    EXPECT_NEAR(r.equity.back() - spec.initial_equity,
                r.premiums + r.settlements + r.interest + r.open_value + r.underlying_moves + r.dividends - r.costs, 1e-6);

    // Without the put's quote, it counts for nothing: only the interest on the
    // strike is left against the dividend.
    m.drop(first.expiry, false, first.strike, {m.dates[t]});
    const Real interest = first.strike * (1.0 - discount);
    ASSERT_LT(interest * 1.01, threshold * 0.99);
    m.dividend[t + 1] = interest * 1.01;
    EXPECT_EQ(entries(runOn(m, spec), OptionEvent::AssignedEarly).size(), 1u);
    m.dividend[t + 1] = interest * 0.99;
    EXPECT_TRUE(entries(runOn(m, spec), OptionEvent::AssignedEarly).empty());

    // Out of the money, or European: never.
    m.dividend[t + 1] = 50.0;
    OptionStrategySpec high = spec;
    high.strike_rule = StrikeRule::Moneyness;
    high.strike_value = 1.25;
    EXPECT_TRUE(entries(runOn(m, high), OptionEvent::AssignedEarly).empty());
    spec.settlement = OptionSettlement::CashPm;
    EXPECT_TRUE(entries(runOn(m, spec), OptionEvent::AssignedEarly).empty());
}

// A call deep in the money the day before an ex-date trades near S - K, above
// its European value on the forward net of the dividend, and its put has no
// bid. It is assigned, whether the put is bid at a cent or at nothing.
TEST(OptionStrategy, ADeepCallIsAssignedWhetherOrNotItsPutHasABid)
{
    SyntheticChain m = makeChain();
    m.dividend.assign(m.dates.size(), 0.0);
    OptionStrategySpec spec = buyWrite();
    spec.settlement = OptionSettlement::Physical;
    spec.strike_rule = StrikeRule::Moneyness;
    spec.strike_value = 0.8;
    const auto first = entries(runOn(m, spec), OptionEvent::Opened).front();
    const std::size_t t = 14;
    const Real dividend = 0.01 * m.close[t];
    m.dividend[t + 1] = dividend;
    const Real intrinsic = m.close[t] - first.strike;
    for (std::size_t r = 0; r < m.tdate.size(); ++r)
        if (m.texpiry[r] == first.expiry && m.tdate[r] <= m.dates[t])
            m.tforward[r] -= dividend / m.tdiscount[r];
    for (const Real bid : {0.01, 0.0})
    {
        SCOPED_TRACE(bid);
        for (std::size_t r = 0; r < m.qdate.size(); ++r)
            if (m.qexpiry[r] == first.expiry && m.qstrike[r] == first.strike && m.qdate[r] == m.dates[t])
            {
                m.qbid[r] = m.qcall[r] ? intrinsic + 0.01 : bid;
                m.qask[r] = m.qcall[r] ? intrinsic + 0.03 : 0.02;
            }
        const auto early = entries(runOn(m, spec), OptionEvent::AssignedEarly);
        ASSERT_EQ(early.size(), 1u);
        EXPECT_EQ(early[0].date, m.dates[t]);
    }
}

// An American put is worth more than parity says: that is not a bad quote.
TEST(OptionStrategy, AmericanQuotesAreHeldAgainstTheTwoBoundsOfParity)
{
    SyntheticChain m = makeChain(20);
    OptionStrategySpec spec = buyWrite();
    const auto first = entries(runOn(m, spec), OptionEvent::Opened).front();
    auto raisePut = [&](SyntheticChain chain, Real by)
    {
        for (std::size_t r = 0; r < chain.qdate.size(); ++r)
            if (chain.qexpiry[r] == first.expiry && chain.qcall[r] == 0 && chain.qstrike[r] == first.strike && chain.qdate[r] == m.dates[3])
            {
                chain.qbid[r] = 0.5 * (chain.qbid[r] + chain.qask[r]) + by - 1e-3;
                chain.qask[r] = chain.qbid[r] + 2e-3;
            }
            else if (chain.qexpiry[r] == first.expiry && chain.qcall[r] == 1 && chain.qstrike[r] == first.strike && chain.qdate[r] == m.dates[3])
            {
                chain.qbid[r] = 0.5 * (chain.qbid[r] + chain.qask[r]) - 1e-3;
                chain.qask[r] = chain.qbid[r] + 2e-3;
            }
        return chain;
    };
    const Real width = first.strike * (1.0 - std::exp(-kRate * (first.expiry - m.dates[3]) / 365.0));
    EXPECT_EQ(runOn(raisePut(m, 0.9 * width), spec).unusable_days.size(), 1u);
    spec.settlement = OptionSettlement::Physical;
    EXPECT_TRUE(runOn(raisePut(m, 0.9 * width), spec).unusable_days.empty());
    const OptionStrategyResult beyond = runOn(raisePut(m, 1.2 * width), spec);
    ASSERT_EQ(beyond.unusable_days.size(), 1u);
    EXPECT_EQ(beyond.unusable_days[0].reason, UnusableReason::ParityGap);
}

// The quotes of an ETF are of another moment than its close, and a few cents
// wide: every pair is out of the bounds at the close and inside them at the
// spot of the quotes. One quote off the others is still caught.
TEST(OptionStrategy, AmericanParityIsCheckedAtTheSpotOfTheQuotes)
{
    OptionStrategySpec spec = buyWrite();
    spec.settlement = OptionSettlement::Physical;
    for (const Real move : {0.01, -0.01})
    {
        SCOPED_TRACE(move);
        SyntheticChain m = makeChain(50);
        m.dividend.assign(m.dates.size(), 0.0);
        // The close, and the forwards that rest on it, are `move` off the quotes.
        m.tparity = m.tforward;
        for (Real &close : m.close)
            close *= 1.0 + move;
        for (Real &forward : m.tforward)
            forward *= 1.0 + move;
        SyntheticChain atClose = m;
        atClose.tparity.clear();
        EXPECT_THROW(runOn(atClose, spec), Error); // no opening within the limit
        atClose.tparity.assign(m.tforward.size(), std::nan(""));
        EXPECT_THROW(runOn(atClose, spec), Error); // no opening within the limit

        const OptionStrategyResult r = runOn(m, spec);
        EXPECT_GT(r.parity_checks, 0);
        EXPECT_TRUE(r.unusable_days.empty());

        const auto first = entries(r, OptionEvent::Opened).front();
        for (std::size_t q = 0; q < m.qdate.size(); ++q)
            if (m.qexpiry[q] == first.expiry && m.qcall[q] != 0 && m.qstrike[q] == first.strike && m.qdate[q] == m.dates[3])
            {
                m.qbid[q] += 1.0;
                m.qask[q] += 1.0;
            }
        const OptionStrategyResult off = runOn(m, spec);
        ASSERT_EQ(off.unusable_days.size(), 1u);
        EXPECT_EQ(off.unusable_days[0].reason, UnusableReason::ParityGap);
    }
}

TEST(OptionStrategy, DeliveryRunsForCoveredCallsOnly)
{
    OptionStrategySpec put = putWrite();
    put.settlement = OptionSettlement::Physical;
    EXPECT_THROW(runOn(makeChain(10), put), Error);
}

TEST(OptionStrategy, AScriptSaysTheSameSpecificationAsTheCode)
{
    const std::string text = "strategy \"put-write\"\n"
                             "underlying SPX\n"
                             "schedule roll at_expiry\n"
                             "options short put(expiry=first_after, days=0, strike=atm_below)\n"
                             "size collateral(100%)\n"
                             "costs fill(half_spread=50%)\n";
    const script::CheckResult checked = script::compile(text);
    ASSERT_TRUE(checked.program);
    OptionStrategySpec facts;
    facts.multiplier = 100.0;
    const OptionStrategySpec fromScript = option_strategy_spec(*checked.program, facts);
    const OptionStrategySpec byHand = putWrite();
    EXPECT_EQ(fromScript.side, byHand.side);
    EXPECT_EQ(fromScript.is_call, byHand.is_call);
    EXPECT_EQ(fromScript.expiry_rule, byHand.expiry_rule);
    EXPECT_EQ(fromScript.expiry_days, byHand.expiry_days);
    EXPECT_EQ(fromScript.strike_rule, byHand.strike_rule);
    EXPECT_EQ(fromScript.size_rule, byHand.size_rule);
    EXPECT_EQ(fromScript.size_value, byHand.size_value);
    EXPECT_EQ(fromScript.roll_rule, byHand.roll_rule);
    EXPECT_EQ(fromScript.half_spread_fraction, byHand.half_spread_fraction);

    const SyntheticChain m = makeChain();
    const OptionStrategyResult a = runOn(m, fromScript);
    const OptionStrategyResult b = runOn(m, byHand);
    EXPECT_EQ(a.equity, b.equity);
    EXPECT_EQ(a.journal.size(), b.journal.size());

    // A delta rule and a roll every N days carry their numbers.
    const script::CheckResult delta = script::compile(
        "strategy \"d\"\nunderlying SPX\nschedule roll every(10d)\noptions long call(expiry=nearest, days=30, strike=delta, value=0.25, within=0.05)\n"
        "size contracts(3)\ncosts fill(0%)\n");
    ASSERT_TRUE(delta.program);
    const OptionStrategySpec d = option_strategy_spec(*delta.program);
    EXPECT_EQ(d.side, OptionSide::Long);
    EXPECT_TRUE(d.is_call);
    EXPECT_EQ(d.strike_rule, StrikeRule::Delta);
    EXPECT_DOUBLE_EQ(d.strike_value, 0.25);
    EXPECT_DOUBLE_EQ(d.delta_within, 0.05);
    EXPECT_EQ(d.roll_rule, RollRule::EveryTradingDays);
    EXPECT_EQ(d.roll_every, 10u);
    EXPECT_EQ(d.size_rule, SizeRule::Contracts);
    EXPECT_DOUBLE_EQ(d.size_value, 3.0);
    EXPECT_DOUBLE_EQ(d.half_spread_fraction, 0.0);

    const script::CheckResult assets = script::compile("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio equal_weight()\n");
    ASSERT_TRUE(assets.program);
    EXPECT_THROW(option_strategy_spec(*assets.program), Error);
}
