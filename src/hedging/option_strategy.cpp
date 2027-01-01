#include "quantBacktest/hedging/option_strategy.hpp"

#include "quantBacktest/core/error.hpp"

#include "quantModeling/models/equity/sabr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <unordered_map>

namespace quantBacktest
{

    namespace
    {

        namespace qm = quantModeling;

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
        constexpr Real kDaysPerYear = 365.0;

        std::uint64_t pairKey(Date a, Date b)
        {
            return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) | static_cast<std::uint32_t>(b);
        }

        std::string number(Real x)
        {
            char buffer[32];
            std::snprintf(buffer, sizeof buffer, "%.6g", x);
            return buffer;
        }

        Real normalCdf(Real x)
        {
            return 0.5 * std::erfc(-x / std::sqrt(2.0));
        }

        bool usable(Real bid, Real ask)
        {
            return !is_missing(bid) && !is_missing(ask) && bid > 0.0 && ask >= bid;
        }

        // Ask below bid; false when one is missing.
        bool crossed(Real bid, Real ask)
        {
            return ask < bid;
        }

        // One listed contract.
        struct Contract
        {
            Date expiry = 0;
            bool is_call = false;
            Real strike = 0.0;

            bool operator==(const Contract &) const = default;
        };

        struct Quote
        {
            Real bid = kNaN;
            Real ask = kNaN;

            bool usable() const { return quantBacktest::usable(bid, ask); }
            Real mid() const { return 0.5 * (bid + ask); }
            Real halfSpread() const { return 0.5 * (ask - bid); }
        };

        struct Terms
        {
            Real forward = kNaN;
            Real discount = kNaN;
            Real parity_forward = kNaN;
        };

        struct Position
        {
            Contract contract;
            Real quantity = 0.0;
            Index opened = 0;
            // Last implied volatility read from a usable mid, and the number of
            // trading days since the last quote within parity, which gives it.
            Real implied = kNaN;
            Index vol_age = 0;
            // Trading days since the last mark at a mid.
            Index mark_age = 0;
            Real mark = kNaN;
            // Forward over close, and the continuous rate of the discount, on the
            // day of `vol_age`: what a day without terms is marked with.
            Real carry = kNaN;
            Real rate = kNaN;
        };

        // Black-76 on the forward to the expiry: the price of the contract and
        // its delta to the underlying close, dV/dS = D N(d1) F / S for a call,
        // D (N(d1) - 1) F / S for a put (F = S e^{(r-q)T}).
        Real modelPrice(const Contract &c, const Terms &terms, Real ttm, Real vol)
        {
            const Real call = qm::black76_call_price(terms.forward, c.strike, ttm, vol, terms.discount);
            return c.is_call ? call : call - terms.discount * (terms.forward - c.strike);
        }

        Real impliedVol(const Contract &c, const Terms &terms, Real ttm, Real price)
        {
            const Real call = c.is_call ? price : price + terms.discount * (terms.forward - c.strike);
            return qm::black76_implied_vol(call, terms.forward, c.strike, ttm, terms.discount);
        }

        Real spotDelta(const Contract &c, const Terms &terms, Real ttm, Real vol, Real spot)
        {
            const Real d1 = (std::log(terms.forward / c.strike) + 0.5 * vol * vol * ttm) / (vol * std::sqrt(ttm));
            const Real n = normalCdf(d1);
            return terms.discount * (c.is_call ? n : n - 1.0) * terms.forward / spot;
        }

        std::string describe(const Quote &q)
        {
            return std::string(crossed(q.bid, q.ask) ? "a crossed quote" : "no usable quote") + " (bid " + number(q.bid) + ", ask " +
                   number(q.ask) + ")";
        }

        std::string describe(const Contract &c)
        {
            return std::string(c.is_call ? "call " : "put ") + number(c.strike) + " expiring " + format_date(c.expiry);
        }

        void validate(const OptionUnderlying &u, const OptionChain &chain, const ExpiryTerms &terms,
                      const FinalSettlements &settlements, const OptionStrategySpec &spec)
        {
            if (u.dates.empty())
                throw Error("the underlying has no date");
            if (u.close.size() != u.dates.size())
                throw Error("the underlying needs one close per date");
            if (!u.cash_rate.empty() && u.cash_rate.size() != u.dates.size())
                throw Error("the cash rate needs one value per date of the underlying");
            if (!u.dividend.empty() && u.dividend.size() != u.dates.size())
                throw Error("the dividend needs one value per date of the underlying");
            for (Index t = 0; t < u.dividend.size(); ++t)
                if (!(u.dividend[t] >= 0.0) || std::isinf(u.dividend[t]))
                    throw Error("the dividend of the underlying on " + format_date(u.dates[t]) + " is not a number at least 0");
            for (Index t = 1; t < u.dates.size(); ++t)
                if (u.dates[t] <= u.dates[t - 1])
                    throw Error("the dates of the underlying must be strictly increasing");

            const Index n = chain.date.size();
            if (chain.expiry.size() != n || chain.is_call.size() != n || chain.strike.size() != n || chain.bid.size() != n ||
                chain.ask.size() != n)
                throw Error("the option chain needs the same number of rows in every column");
            for (Index r = 1; r < n; ++r)
                if (chain.date[r] < chain.date[r - 1])
                    throw Error("the rows of the option chain must be sorted by date");
            for (Index r = 0; r < n; ++r)
            {
                if (!(chain.strike[r] > 0.0))
                    throw Error("a strike of the chain is not positive, on " + format_date(chain.date[r]));
                if (chain.expiry[r] < chain.date[r])
                    throw Error("a quote of the chain on " + format_date(chain.date[r]) + " is for an expiry already past");
            }

            const Index m = terms.date.size();
            if (terms.expiry.size() != m || terms.forward.size() != m || terms.discount.size() != m ||
                (!terms.parity_forward.empty() && terms.parity_forward.size() != m))
                throw Error("the expiry terms need the same number of rows in every column");
            if (settlements.value.size() != settlements.expiry.size())
                throw Error("the final settlements need one value per expiry");

            if (is_missing(spec.half_spread_fraction))
                throw Error("the fill has no default: declare the fraction of the quoted half-spread paid on every fill");
            if (!(spec.half_spread_fraction >= 0.0 && spec.half_spread_fraction <= 1.0))
                throw Error("the fraction of the half-spread paid on a fill must be between 0 and 1");
            if (!(spec.multiplier > 0.0))
                throw Error("the contract multiplier must be positive");
            if (!(spec.expiry_days >= 0.0))
                throw Error("the expiry rule needs a number of calendar days at least 0");
            if (!(spec.initial_equity > 0.0))
                throw Error("the initial equity must be positive");
            const bool shortCall = spec.side == OptionSide::Short && spec.is_call;
            const bool shortPut = spec.side == OptionSide::Short && !spec.is_call;
            if (shortCall && spec.size_rule != SizeRule::Covered)
                throw Error("a short call is covered by the underlying: size it with the rule 'covered'");
            if (spec.size_rule == SizeRule::Covered && !shortCall)
                throw Error("covered sizing is for short calls only");
            if (spec.settlement == OptionSettlement::Physical && !shortCall)
                throw Error("options settled by delivery run for written calls covered by the shares only: early exercise is not "
                            "modelled for the others");
            if (spec.size_rule == SizeRule::Covered && u.dividend.empty())
                throw Error("a covered call holds the underlying: give its dividends, one value per date (zeros if it pays none)");
            if ((spec.size_rule == SizeRule::Collateral || spec.size_rule == SizeRule::CollateralWithPremium) && !shortPut)
                throw Error("collateral sizing is for short puts only");
            if (!(spec.size_value > 0.0))
                throw Error("the size must be positive");
            if ((spec.size_rule == SizeRule::CollateralWithPremium || spec.size_rule == SizeRule::Covered) && spec.size_value > 1.0)
                throw Error("a written option is backed by at most 100% of equity");
            if (spec.size_rule == SizeRule::Contracts && spec.size_value != std::floor(spec.size_value))
                throw Error("a number of contracts must be whole");
            if (spec.strike_rule == StrikeRule::Moneyness && !(spec.strike_value > 0.0))
                throw Error("the moneyness of the strike rule must be positive");
            if (spec.strike_rule == StrikeRule::Delta)
            {
                if (!(spec.delta_within > 0.0))
                    throw Error("a delta rule needs a positive tolerance");
                const bool sign = spec.is_call ? spec.strike_value > 0.0 && spec.strike_value < 1.0
                                               : spec.strike_value < 0.0 && spec.strike_value > -1.0;
                if (!sign)
                    throw Error("the target delta must lie in (0, 1) for a call and in (-1, 0) for a put");
            }
            if (spec.roll_rule == RollRule::EveryTradingDays && spec.roll_every == 0)
                throw Error("a roll every N trading days needs N > 0");
            if (!is_missing(spec.max_expiry_days) && !(spec.max_expiry_days > spec.expiry_days))
                throw Error("the expiry band of the filtered chain must reach beyond the target of the expiry rule");
            if (!is_missing(spec.max_abs_log_moneyness) && !(spec.max_abs_log_moneyness > 0.0))
                throw Error("the log-moneyness band of the filtered chain must be positive");
        }

        std::string conventions(const OptionStrategySpec &spec, bool hasRate)
        {
            const bool physical = spec.settlement == OptionSettlement::Physical;
            std::string c;
            if (physical)
                c = "options: American, settled by delivery of the shares; a call in the money at the close of its expiry is assigned, its "
                    "shares leaving at the strike; before expiry, a call is assigned on the last close before an ex-date when the "
                    "dividend is worth more than the put of the same strike plus the interest on the strike to the expiry "
                    "(its holder's best choice, not what every holder does), and the next call is then written on the following close";
            else
            {
                c = "options: European, settled in cash at expiry from ";
                c += spec.settlement == OptionSettlement::CashAm ? "the final settlement value of the expiry (AM)"
                                                                 : "the close of the underlying on the expiry date (PM)";
            }
            c += "; multiplier " + number(spec.multiplier);
            c += "; decision and fills at the close, at the mid plus " + number(100.0 * spec.half_spread_fraction) +
                 "% of the quoted half-spread on a purchase, minus it on a sale; no fill without a usable quote (bid > 0, ask >= bid)";
            c += "; marks: the mid of a usable quote, otherwise Black-76 at the contract's last implied volatility with the "
                 "day's forward and discount, that volatility being at most " +
                 std::to_string(spec.max_model_mark_age) + " trading days old";
            c += "; a quote whose ask is below its bid is not usable";
            c += physical ? "; put-call parity checked on every held or chosen strike as the two bounds it gives American options, S - PV(D) - K "
                            "<= C - P <= S - K DF, S the spot the options of the expiry imply when it is given, else the close, beyond the sum of the two half-spreads; implied volatilities and model marks ignore early "
                            "exercise"
                          : "; put-call parity checked on every held or chosen strike, within the sum of the two half-spreads";
            c += "; the run lists every day whose data could not be used: a quote beyond parity gives way to the model, unless "
                 "parity fails on most strikes of the expiry, the forward being then the suspect; the mark is the mid without a "
                 "forward to check it, and without a quote either the model at the last implied volatility, on a forward that follows the close of the index, or "
                 "the last mark when that is not possible; an opening, or a renewal with both its legs, waits "
                 "for the next close, for at most " +
                 std::to_string(spec.max_model_mark_age) + " trading days, a day without a close not counting";
            c += "; time to expiry in calendar days / 365; delta is dV/dS of the underlying close; implied volatilities by the "
                 "quantModeling library";
            const std::string share = number(100.0 * spec.size_value) + "% of equity";
            switch (spec.size_rule)
            {
                case SizeRule::Collateral:
                    c += "; short puts sized so that strike x multiplier x contracts is at most " + share;
                    break;
                case SizeRule::CollateralWithPremium:
                    c += "; short puts sized so that the strike discounted to the expiry x multiplier x contracts is at most " + share +
                         " plus the premium received";
                    break;
                case SizeRule::Covered:
                    c += "; short calls each covered by multiplier units of the underlying, sized so that (close - premium) x multiplier x "
                         "contracts is at most " +
                         share +
                         "; the underlying is bought and sold at its close, at no cost, and its dividends are paid in cash on the ex-date and "
                         "reinvested at the next renewal; it is kept while an opening waits, and a day without its close is an error";
                    break;
                case SizeRule::Notional:
                    c += "; contracts sized so that close x multiplier x contracts is at most " + share;
                    break;
                case SizeRule::Contracts:
                    c += "; " + number(spec.size_value) + " contracts";
                    break;
            }
            c += ", rounded down";
            if (spec.side == OptionSide::Short && !spec.is_call)
                c += spec.size_rule == SizeRule::CollateralWithPremium
                         ? "; a short put holds its strike discounted to the expiry x multiplier x contracts of cash at its opening"
                         : "; a short put holds strike x multiplier x contracts of cash aside";
            c += spec.roll_rule == RollRule::AtExpiry ? "; held to expiry, renewed at the close of the day it settles"
                                                      : "; renewed every " + std::to_string(spec.roll_every) + " trading days";
            c += hasRate ? "; cash earns the simple rate given for each period" : "; cash earns no interest (no rate was given)";
            if (!is_missing(spec.max_expiry_days))
                c += "; chain filtered to expiries within " + number(spec.max_expiry_days) + " calendar days";
            if (!is_missing(spec.max_abs_log_moneyness))
                c += "; chain filtered to |log(strike / close)| <= " + number(spec.max_abs_log_moneyness);
            return c;
        }

        class Run
        {
          public:
            Run(const OptionUnderlying &u, const OptionChain &chain, const ExpiryTerms &terms,
                const FinalSettlements &settlements, const OptionStrategySpec &spec, const RunControl &control)
                : u_(u), chain_(chain), spec_(spec), control_(control)
            {
                for (Index r = 0; r < terms.date.size(); ++r)
                    terms_[pairKey(terms.date[r], terms.expiry[r])] = {terms.forward[r], terms.discount[r],
                                                                       terms.parity_forward.empty() ? kNaN : terms.parity_forward[r]};
                for (Index r = 0; r < settlements.expiry.size(); ++r)
                    settlements_[settlements.expiry[r]] = settlements.value[r];
                indexChain();
                for (Index r = 0; r < chain.date.size(); ++r)
                    if (crossed(chain.bid[r], chain.ask[r]))
                        ++result_.crossed_quotes;
                result_.conventions = conventions(spec, !u.cash_rate.empty());
            }

            OptionStrategyResult run()
            {
                cash_ = spec_.initial_equity;
                for (Index t = 0; t < u_.dates.size(); ++t)
                {
                    control_.check_cancelled();
                    t_ = t;
                    if (t > 0 && !u_.cash_rate.empty())
                    {
                        const Real interest = cash_ * u_.cash_rate[t];
                        cash_ += interest;
                        result_.interest += interest;
                    }
                    holdUnderlying();
                    settle();
                    if (position_)
                        mark();
                    trade();
                    assignBeforeDividend();
                    record();
                    control_.report(static_cast<double>(t + 1) / static_cast<double>(u_.dates.size()));
                }
                result_.open_value = optionsValue();
                return std::move(result_);
            }

          private:
            const OptionUnderlying &u_;
            const OptionChain &chain_;
            const OptionStrategySpec &spec_;
            const RunControl &control_;

            std::unordered_map<std::uint64_t, Terms> terms_;
            std::unordered_map<Date, Real> settlements_;
            // Rows of the chain for each date of the underlying: [first, last).
            std::vector<std::pair<Index, Index>> rows_;

            OptionStrategyResult result_;
            std::optional<Position> position_;
            Real cash_ = 0.0;
            // Units of the underlying held against the short calls.
            Real units_ = 0.0;
            Index t_ = 0;
            // The day's data on the held contract cannot be trusted or checked: it
            // is not sold today.
            bool suspect_ = false;
            // Trading days the opening or the sale back has waited, the current one included.
            Index waited_ = 0;

            Date today() const { return u_.dates[t_]; }
            Real close() const { return u_.close[t_]; }
            Real ttm(Date expiry) const { return static_cast<Real>(expiry - today()) / kDaysPerYear; }

            void indexChain()
            {
                rows_.assign(u_.dates.size(), {0, 0});
                Index r = 0;
                const Index n = chain_.date.size();
                for (Index t = 0; t < u_.dates.size(); ++t)
                {
                    if (r < n && chain_.date[r] < u_.dates[t])
                        throw Error("the option chain has a quote on " + format_date(chain_.date[r]) +
                                    ", a date outside the calendar of the underlying");
                    const Index first = r;
                    while (r < n && chain_.date[r] == u_.dates[t])
                        ++r;
                    rows_[t] = {first, r};
                }
                if (r < n)
                    throw Error("the option chain has a quote on " + format_date(chain_.date[r]) +
                                ", a date outside the calendar of the underlying");
            }

            // A row the rules look at: a usable quote, or a crossed one.
            bool listed(Index r) const
            {
                return usable(chain_.bid[r], chain_.ask[r]) || crossed(chain_.bid[r], chain_.ask[r]);
            }

            Contract contractAt(Index r) const { return {chain_.expiry[r], chain_.is_call[r] != 0, chain_.strike[r]}; }

            std::optional<Quote> quote(const Contract &c) const
            {
                for (Index r = rows_[t_].first; r < rows_[t_].second; ++r)
                    if (contractAt(r) == c)
                        return Quote{chain_.bid[r], chain_.ask[r]};
                return std::nullopt;
            }

            std::optional<Terms> terms(Date expiry) const
            {
                const auto it = terms_.find(pairKey(today(), expiry));
                if (it == terms_.end() || !(it->second.forward > 0.0) || !(it->second.discount > 0.0))
                    return std::nullopt;
                return it->second;
            }

            // Why the day's data cannot be used, for one contract or for the
            // opening of any.
            struct Obstacle
            {
                UnusableReason reason;
                Date expiry = 0; // 0 when no expiry is concerned
                std::string detail;
            };

            Obstacle noTerms(Date expiry) const
            {
                return {UnusableReason::NoTerms, expiry,
                        "no forward and discount for the expiry " + format_date(expiry) + " on " + format_date(today())};
            }

            void report(const Obstacle &o, UnusableAction action)
            {
                result_.unusable_days.push_back({today(), o.expiry, o.reason, action, o.detail});
            }

            Real optionsValue() const
            {
                return position_ ? position_->quantity * spec_.multiplier * position_->mark : 0.0;
            }

            Real underlyingValue() const { return units_ == 0.0 ? 0.0 : units_ * close(); }

            // The day's price move and dividends of the underlying held since the
            // previous close.
            void holdUnderlying()
            {
                if (units_ == 0.0)
                    return;
                if (is_missing(close()))
                    throw Error("the underlying held against the calls has no close on " + format_date(today()));
                result_.underlying_moves += units_ * (close() - u_.close[t_ - 1]);
                const Real paid = units_ * u_.dividend[t_];
                cash_ += paid;
                result_.dividends += paid;
            }

            void tradeUnderlying(Real target)
            {
                const Real traded = target - units_;
                if (traded == 0.0)
                    return;
                cash_ -= traded * close();
                units_ = target;
                OptionJournalEntry line;
                line.date = today();
                line.strike = kNaN;
                line.quantity = traded;
                line.price = close();
                line.mid = close();
                line.event = OptionEvent::UnderlyingTraded;
                result_.journal.push_back(line);
            }

            Real collateral() const
            {
                if (!position_ || position_->quantity >= 0.0 || position_->contract.is_call)
                    return 0.0;
                return -position_->quantity * spec_.multiplier * position_->contract.strike;
            }

            // Settles a held contract whose expiry is today or was before today
            // (the next date of the calendar).
            void settle()
            {
                if (!position_ || position_->contract.expiry > today())
                    return;
                const Contract &c = position_->contract;
                Real level = kNaN;
                if (spec_.settlement == OptionSettlement::CashAm)
                {
                    const auto it = settlements_.find(c.expiry);
                    if (it == settlements_.end() || is_missing(it->second))
                        throw Error("no final settlement value for the expiry " + format_date(c.expiry) + " of the held " +
                                    describe(c));
                    level = it->second;
                }
                else
                {
                    if (c.expiry != today() || is_missing(close()))
                        throw Error("a PM-settled expiry needs the close of the underlying on " + format_date(c.expiry));
                    level = close();
                }
                const Real payoff = c.is_call ? std::max(level - c.strike, 0.0) : std::max(c.strike - level, 0.0);
                if (spec_.settlement == OptionSettlement::Physical && payoff > 0.0)
                {
                    deliver(payoff, OptionEvent::Assigned);
                    return;
                }
                const Real flow = position_->quantity * spec_.multiplier * payoff;
                cash_ += flow;
                result_.settlements += flow;
                result_.journal.push_back({today(), c.expiry, c.is_call, c.strike, position_->quantity, payoff, payoff, 0.0, kNaN,
                                           OptionEvent::Settled});
                position_.reset();
            }

            // The written calls are exercised: the shares that cover them leave at the
            // strike. Against the close that is `payoff` a share, the cost booked in
            // `settlements`.
            void deliver(Real payoff, OptionEvent event)
            {
                const Contract c = position_->contract;
                const Real calls = position_->quantity;
                const Real shares = calls * spec_.multiplier; // negative: out of the book
                result_.settlements += shares * payoff;
                result_.journal.push_back({today(), c.expiry, c.is_call, c.strike, calls, payoff, payoff, 0.0, kNaN, event});
                OptionJournalEntry line;
                line.date = today();
                line.strike = kNaN;
                line.quantity = shares;
                line.price = c.strike;
                line.mid = close();
                line.event = OptionEvent::UnderlyingTraded;
                result_.journal.push_back(line);
                units_ += shares;
                cash_ -= shares * c.strike;
                position_.reset();
            }

            // The holder of an American call only ever gains by exercising it right
            // before an ex-date (Merton 1973, "Theory of rational option pricing").
            // Exercised on the last close before it, the call gives S - K; kept, it is
            // worth a European call on S - D, which put-call parity writes
            // P + (S - D) - K DF. So it is exercised when D > P + K (1 - DF), P the put of
            // the same strike at its mid. A later dividend before the expiry is not
            // counted. The dividend of the next date is known that day: it is
            // declared weeks ahead.
            void assignBeforeDividend()
            {
                if (spec_.settlement != OptionSettlement::Physical || !position_ || t_ + 1 >= u_.dates.size())
                    return;
                const Position &p = *position_;
                const Contract &c = p.contract;
                const Real dividend = u_.dividend[t_ + 1];
                const Real payoff = close() - c.strike;
                if (!(dividend > 0.0) || !(payoff > 0.0))
                    return;
                const Real tau = ttm(c.expiry);
                const std::optional<Terms> day = terms(c.expiry);
                const Terms tm = day ? *day : Terms{p.carry * close(), std::exp(-p.rate * tau)};
                const Contract twin{c.expiry, false, c.strike};
                const std::optional<Quote> q = quote(twin);
                // Without a usable quote (a bid of 0, common against a call deep in
                // the money), the put counts for nothing: the writer's worst case. The
                // implied volatility of the call would not do: an American call that
                // trades near S - K before a dividend gives parity back, and the put
                // would then offset the dividend it is weighed against.
                const Real put = q && q->usable() ? q->mid() : 0.0;
                if (dividend > put + c.strike * (1.0 - tm.discount))
                    deliver(payoff, OptionEvent::AssignedEarly);
            }

            void keepTerms(Position &p, const Terms &tm) const
            {
                p.carry = tm.forward / close(); // NaN without a close
                p.rate = -std::log(tm.discount) / ttm(p.contract.expiry);
            }

            void mark()
            {
                Position &p = *position_;
                const std::optional<Quote> q = quote(p.contract);
                const std::optional<Terms> tm = terms(p.contract.expiry);
                const bool quoted = q && q->usable();
                std::optional<Obstacle> obstacle;
                if (!tm)
                    obstacle = noTerms(p.contract.expiry);
                else if (quoted)
                    obstacle = parityGap(p.contract, *tm);
                // Without a usable quote the sale is refused by fill(), as an order.
                suspect_ = obstacle.has_value();
                const bool badForward = obstacle && obstacle->reason == UnusableReason::BadForward;

                ++p.mark_age;
                ++p.vol_age;
                if (quoted && (!obstacle || !tm || badForward))
                {
                    p.mark = q->mid();
                    p.mark_age = 0;
                    ++result_.mid_marks;
                    if (obstacle)
                    {
                        report(*obstacle, UnusableAction::MarkedAtMid);
                        return;
                    }
                    // A checked quote that gives no volatility keeps the last one.
                    p.vol_age = 0;
                    keepTerms(p, *tm);
                    const Real vol = impliedVol(p.contract, *tm, ttm(p.contract.expiry), p.mark);
                    if (!is_missing(vol))
                        p.implied = vol;
                    return;
                }

                if (!obstacle)
                    obstacle = Obstacle{UnusableReason::NoQuote, p.contract.expiry,
                                        "the held " + describe(p.contract) + " has " + (q ? describe(*q) : "no quote") + " on " +
                                            format_date(today())};
                const Index limit = spec_.max_model_mark_age;
                if (tm && !is_missing(p.implied) && p.vol_age <= limit)
                {
                    p.mark = modelPrice(p.contract, *tm, ttm(p.contract.expiry), p.implied);
                    ++result_.model_marks;
                    result_.oldest_model_mark = std::max(result_.oldest_model_mark, p.vol_age);
                    report(*obstacle, UnusableAction::MarkedByModel);
                    return;
                }
                if (!tm && !is_missing(p.implied) && p.vol_age <= limit && !is_missing(p.carry) && !is_missing(close()))
                {
                    // No terms either: the forward follows the close of the index, so
                    // that a crash without quotes is not hidden until they return.
                    const Real tau = ttm(p.contract.expiry);
                    p.mark = modelPrice(p.contract, {p.carry * close(), std::exp(-p.rate * tau)}, tau, p.implied);
                    ++result_.index_marks;
                    result_.oldest_model_mark = std::max(result_.oldest_model_mark, p.vol_age);
                    report(*obstacle, UnusableAction::MarkedOnIndex);
                    return;
                }
                if (p.mark_age > limit)
                    throw Error("the held " + describe(p.contract) + " has had no usable quote for " + std::to_string(p.mark_age) +
                                " trading days on " + format_date(today()) + ", more than the declared limit of " +
                                std::to_string(limit) + "; that day: " + obstacle->detail);
                // No quote, no model and no close to follow: the last mark stands.
                ++result_.carried_marks;
                result_.oldest_model_mark = std::max(result_.oldest_model_mark, p.mark_age);
                report(*obstacle, UnusableAction::MarkCarried);
            }

            // |C - P - D (F - K)| within the sum of the two half-spreads, when the
            // call and the put of the strike both have a usable quote; the
            // violation otherwise.
            std::optional<Obstacle> parityGap(const Contract &c, const Terms &tm)
            {
                const std::optional<Quote> call = quote({c.expiry, true, c.strike});
                const std::optional<Quote> put = quote({c.expiry, false, c.strike});
                if (!call || !put || !call->usable() || !put->usable())
                    return std::nullopt;
                const Real gap = parityDistance(*call, *put, c.strike, tm);
                const Real band = call->halfSpread() + put->halfSpread();
                ++result_.parity_checks;
                if (withinParity(*call, *put, c.strike, tm))
                    return std::nullopt;
                const auto [failed, checked] = parityFailures(c.expiry, tm);
                const bool forward = 2 * failed > checked && checked > 1;
                return Obstacle{forward ? UnusableReason::BadForward : UnusableReason::ParityGap, c.expiry,
                                "put-call parity fails on " + format_date(today()) + " at the strike " + number(c.strike) + " expiring " +
                                    format_date(c.expiry) + (spec_.settlement == OptionSettlement::Physical ? ": C - P is out of its American bounds by " : ": C - P - D(F - K) = ") + number(gap) +
                                    ", beyond the sum of the half-spreads " + number(band) + "; it fails on " + std::to_string(failed) +
                                    " of the " + std::to_string(checked) + " strikes of the expiry that can be checked" +
                                    (forward ? ": the forward is the suspect, not the quote" : "")};
            }

            // C - P - D (F - K) for European options. For American ones parity is
            // two bounds, S - PV(D) - K <= C - P <= S - K DF, with S - PV(D) = D F (Hull,
            // "Options, Futures, and Other Derivatives", put-call parity of
            // American options with dividends): the signed distance to the nearest
            // one, 0 between them. S is the spot when the options were quoted,
            // which their own forward gives: on an ETF the move since the close
            // is often wider than the two half-spreads.
            Real parityDistance(const Quote &call, const Quote &put, Real strike, const Terms &tm) const
            {
                const Real spread = call.mid() - put.mid();
                if (spec_.settlement != OptionSettlement::Physical)
                    return spread - tm.discount * (tm.forward - strike);
                const Real moved = tm.parity_forward > 0.0 ? tm.discount * (tm.parity_forward - tm.forward) : 0.0;
                const Real low = tm.discount * tm.forward + moved - strike;
                // Without a close, the European value stands for the upper bound: it is lower.
                const Real high = std::max(low, (is_missing(close()) ? tm.discount * tm.forward : close()) + moved - strike * tm.discount);
                return spread < low ? spread - low : std::max(spread - high, 0.0);
            }

            bool withinParity(const Quote &call, const Quote &put, Real strike, const Terms &tm) const
            {
                const Real gap = parityDistance(call, put, strike, tm);
                return std::abs(gap) <= call.halfSpread() + put.halfSpread() + 1e-9 * std::max(1.0, strike);
            }

            // Strikes of the expiry on which parity fails today, among those whose
            // call and put both have a usable quote: one strike off is a bad quote,
            // most of them off is a bad forward.
            std::pair<Index, Index> parityFailures(Date expiry, const Terms &tm) const
            {
                std::map<Real, std::pair<Quote, Quote>> strikes;
                for (Index r = rows_[t_].first; r < rows_[t_].second; ++r)
                    if (chain_.expiry[r] == expiry && usable(chain_.bid[r], chain_.ask[r]))
                    {
                        auto &[call, put] = strikes[chain_.strike[r]];
                        (chain_.is_call[r] != 0 ? call : put) = Quote{chain_.bid[r], chain_.ask[r]};
                    }
                Index failed = 0, checked = 0;
                for (const auto &[strike, pair] : strikes)
                    if (pair.first.usable() && pair.second.usable())
                    {
                        ++checked;
                        failed += withinParity(pair.first, pair.second, strike, tm) ? 0 : 1;
                    }
                return {failed, checked};
            }

            bool rollDue() const
            {
                if (!position_)
                    return true;
                return spec_.roll_rule == RollRule::EveryTradingDays && t_ - position_->opened >= spec_.roll_every;
            }

            // Buys (quantity > 0) or sells at the close; false when the quote is
            // not usable, the order being journaled as rejected.
            bool fill(const Contract &c, Real quantity, Real delta, OptionEvent event)
            {
                const std::optional<Quote> q = quote(c);
                if (!q || !q->usable())
                {
                    result_.journal.push_back({today(), c.expiry, c.is_call, c.strike, quantity, kNaN, kNaN, 0.0, delta,
                                               OptionEvent::RejectedNoQuote});
                    return false;
                }
                const Real half = spec_.half_spread_fraction * q->halfSpread();
                const Real price = quantity > 0.0 ? q->mid() + half : q->mid() - half;
                const Real premium = -quantity * spec_.multiplier * q->mid();
                const Real cost = std::abs(quantity) * spec_.multiplier * half;
                cash_ += premium - cost;
                result_.premiums += premium;
                result_.costs += cost;
                result_.journal.push_back({today(), c.expiry, c.is_call, c.strike, quantity, price, q->mid(), cost, delta, event});
                return true;
            }

            // The trade due today waits for the next close.
            void postpone(const Obstacle &obstacle)
            {
                if (++waited_ > spec_.max_model_mark_age)
                    throw Error((position_ ? "the held " + describe(position_->contract) + " could not be renewed for "
                                           : std::string("no position could be opened for ")) +
                                std::to_string(waited_) + " trading days on " + format_date(today()) +
                                ", more than the declared limit of " + std::to_string(spec_.max_model_mark_age) + "; that day: " +
                                obstacle.detail);
                report(obstacle, position_ ? UnusableAction::ClosingPostponed : UnusableAction::OpeningPostponed);
            }

            void trade()
            {
                if (!rollDue())
                    return;
                // A roll is one decision: the held contract is sold only on a day
                // that also gives the next one, except without a close.
                const std::optional<Quote> heldQuote = position_ ? quote(position_->contract) : std::nullopt;
                std::optional<Obstacle> obstacle;
                Choice choice;
                if (position_ && suspect_)
                {
                    // Its reason is in the report of the day's mark.
                    const UnusableDay &marked = result_.unusable_days.back();
                    obstacle = Obstacle{marked.reason, marked.expiry, marked.detail};
                }
                else if (!position_ || (heldQuote && heldQuote->usable()))
                    choice = choose(obstacle);
                if (obstacle && obstacle->reason != UnusableReason::NoClose)
                {
                    postpone(*obstacle);
                    return;
                }
                if (position_)
                {
                    const Position held = *position_;
                    if (!fill(held.contract, -held.quantity, kNaN, OptionEvent::Closed))
                        return; // still held: sold back on the next close with a usable quote
                    position_.reset();
                }
                if (obstacle)
                {
                    // No close, no strike to choose: listed, and not counted in the wait.
                    report(*obstacle, UnusableAction::OpeningPostponed);
                    return;
                }
                waited_ = 0;
                const Contract &contract = choice.contract;
                const Real delta = choice.delta;
                const Real equity = cash_ + optionsValue() + underlyingValue();
                // What a written option brings per unit: the quote of a contract
                // chosen without an obstacle is usable.
                const Quote quoted = *quote(contract);
                const Real premium = quoted.mid() - spec_.half_spread_fraction * quoted.halfSpread();
                // Cash that grows to the strike at the expiry, per unit.
                Real reserve = contract.strike;
                Real quantity = 0.0;
                switch (spec_.size_rule)
                {
                    case SizeRule::Collateral:
                        quantity = std::floor(spec_.size_value * equity / (contract.strike * spec_.multiplier));
                        break;
                    case SizeRule::CollateralWithPremium:
                        reserve = contract.strike * choice.terms.discount;
                        if (!(reserve > premium))
                            throw Error("the premium of the " + describe(contract) + " on " + format_date(today()) +
                                        " is not below its discounted strike: the puts cannot be sized");
                        quantity = std::floor(spec_.size_value * equity / ((reserve - premium) * spec_.multiplier));
                        break;
                    case SizeRule::Covered:
                        if (!(close() > premium))
                            throw Error("the premium of the " + describe(contract) + " on " + format_date(today()) +
                                        " is not below the close of the underlying: the calls cannot be covered");
                        quantity = std::floor(spec_.size_value * equity / ((close() - premium) * spec_.multiplier));
                        break;
                    case SizeRule::Notional:
                        quantity = std::floor(spec_.size_value * equity / (close() * spec_.multiplier));
                        break;
                    case SizeRule::Contracts:
                        quantity = spec_.size_value;
                        break;
                }
                if (quantity < 1.0)
                    throw Error("the size rule gives no whole contract on " + format_date(today()) + " for the " + describe(contract) +
                                " (equity " + number(equity) + ")");
                if (spec_.side == OptionSide::Short)
                    quantity = -quantity;
                if (!fill(contract, quantity, delta, OptionEvent::Opened))
                    return; // tried again on the next close
                const Real mid = quoted.mid();
                position_ = Position{contract, quantity, t_, impliedVol(contract, choice.terms, ttm(contract.expiry), mid), 0, 0, mid};
                keepTerms(*position_, choice.terms);
                if (spec_.size_rule == SizeRule::Covered)
                    tradeUnderlying(-quantity * spec_.multiplier);
                const Real reserved = collateral() * reserve / contract.strike;
                if (cash_ < reserved - 1e-9 * reserved)
                    throw Error("the short " + describe(contract) + " opened on " + format_date(today()) + " needs " +
                                number(reserved) + " of cash as collateral; the cash is " + number(cash_) +
                                ", a shortfall of " + number(reserved - cash_));
                if (cash_ < -1e-9 * equity)
                    throw Error("the purchase of the " + describe(contract) + " on " + format_date(today()) +
                                " costs more than the cash: a shortfall of " + number(-cash_));
            }

            // The contract the rules choose today, with the terms of its expiry and
            // its delta when it was computed.
            struct Choice
            {
                Contract contract;
                Terms terms;
                Real delta = kNaN;
            };

            // `obstacle` is set, and the choice empty, when the day's data gives
            // nothing to choose from or cannot be trusted. A rule that cannot be
            // met, or a band of the filtered chain too narrow for it, is an error.
            Choice choose(std::optional<Obstacle> &obstacle)
            {
                const Date day = today();
                if (is_missing(close()))
                {
                    obstacle = Obstacle{UnusableReason::NoClose, 0, "no close of the underlying on " + format_date(day)};
                    return {};
                }
                // The expiry: among those quoted today for the type, with at least one
                // usable or crossed quote. A crossed quote stays a candidate so that the
                // rules never go silently to another contract: if it wins, the
                // opening waits.
                std::vector<Date> expiries;
                for (Index r = rows_[t_].first; r < rows_[t_].second; ++r)
                    if ((chain_.is_call[r] != 0) == spec_.is_call && listed(r) && chain_.expiry[r] > day)
                        expiries.push_back(chain_.expiry[r]);
                std::sort(expiries.begin(), expiries.end());
                expiries.erase(std::unique(expiries.begin(), expiries.end()), expiries.end());
                if (expiries.empty())
                {
                    obstacle = Obstacle{UnusableReason::NoQuote, 0,
                                        "no listed " + std::string(spec_.is_call ? "call" : "put") + " with a usable quote on " +
                                            format_date(day) + ": the expiry rule has nothing to choose from"};
                    return {};
                }
                std::optional<Date> chosen;
                const Real target = spec_.expiry_days;
                if (spec_.expiry_rule == ExpiryRule::Nearest)
                {
                    Real best = std::numeric_limits<Real>::infinity();
                    for (Date e : expiries)
                    {
                        const Real gap = std::abs(static_cast<Real>(e - day) - target);
                        if (gap <= best) // ties to the later expiry
                        {
                            best = gap;
                            chosen = e;
                        }
                    }
                    if (!is_missing(spec_.max_expiry_days) && spec_.max_expiry_days - target < best)
                        throw Error("the expiry chosen on " + format_date(day) + " is " + number(best) +
                                    " days from the target, more than the target is from the edge of the filtered chain (" +
                                    number(spec_.max_expiry_days) + " days): a nearer expiry may have been left out");
                }
                else
                {
                    for (Date e : expiries)
                        if (static_cast<Real>(e - day) > target)
                        {
                            chosen = e;
                            break;
                        }
                    if (!chosen)
                        throw Error("no listed expiry later than " + number(target) + " days on " + format_date(day));
                }
                const Date expiry = *chosen;
                const std::optional<Terms> found = terms(expiry);
                if (!found)
                {
                    obstacle = noTerms(expiry);
                    return {};
                }
                const Terms tm = *found;

                struct Candidate
                {
                    Real strike;
                    Real mid;
                    bool crossed;
                };
                std::vector<Candidate> candidates;
                for (Index r = rows_[t_].first; r < rows_[t_].second; ++r)
                    if (chain_.expiry[r] == expiry && (chain_.is_call[r] != 0) == spec_.is_call && listed(r))
                        candidates.push_back({chain_.strike[r], 0.5 * (chain_.bid[r] + chain_.ask[r]), crossed(chain_.bid[r], chain_.ask[r])});
                std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b)
                          { return a.strike < b.strike; });

                const Real spot = close();
                Real deltaChosen = kNaN;
                std::optional<Index> pick;
                auto nearest = [&](Real level)
                {
                    Real best = std::numeric_limits<Real>::infinity();
                    for (Index i = 0; i < candidates.size(); ++i)
                    {
                        const Real gap = std::abs(candidates[i].strike - level);
                        if (gap < best) // ties to the lower strike, the list being sorted
                        {
                            best = gap;
                            pick = i;
                        }
                    }
                };
                switch (spec_.strike_rule)
                {
                    case StrikeRule::Atm:
                        nearest(spot);
                        break;
                    case StrikeRule::Moneyness:
                        nearest(spec_.strike_value * spot);
                        break;
                    case StrikeRule::AtmBelow:
                        for (Index i = 0; i < candidates.size(); ++i)
                            if (candidates[i].strike <= spot)
                                pick = i;
                        break;
                    case StrikeRule::AtmAbove:
                        for (Index i = candidates.size(); i-- > 0;)
                            if (candidates[i].strike >= spot)
                                pick = i;
                        break;
                    case StrikeRule::Delta:
                    {
                        const Real tau = ttm(expiry);
                        Real best = std::numeric_limits<Real>::infinity();
                        for (Index i = 0; i < candidates.size(); ++i)
                        {
                            const Contract c{expiry, spec_.is_call, candidates[i].strike};
                            const Real vol = impliedVol(c, tm, tau, candidates[i].mid);
                            if (is_missing(vol))
                                continue;
                            const Real d = spotDelta(c, tm, tau, vol, spot);
                            if (std::abs(d - spec_.strike_value) < best)
                            {
                                best = std::abs(d - spec_.strike_value);
                                pick = i;
                                deltaChosen = d;
                            }
                        }
                        if (pick && !candidates[*pick].crossed && best > spec_.delta_within)
                            throw Error("no strike expiring " + format_date(expiry) + " has a delta within " + number(spec_.delta_within) +
                                        " of " + number(spec_.strike_value) + " on " + format_date(day) + " (the nearest is " +
                                        number(deltaChosen) + ")");
                        break;
                    }
                }
                if (!pick)
                    throw Error("the strike rule finds no strike expiring " + format_date(expiry) + " on " + format_date(day));
                const Contract contract{expiry, spec_.is_call, candidates[*pick].strike};
                if (candidates[*pick].crossed)
                {
                    obstacle = Obstacle{UnusableReason::NoQuote, expiry,
                                        "the " + describe(contract) + " that the rules choose on " + format_date(day) + " has " +
                                            describe(*quote(contract))};
                    return {};
                }
                if (!is_missing(spec_.max_abs_log_moneyness) && (*pick == 0 || *pick + 1 == candidates.size()))
                    throw Error("the " + describe(contract) + " chosen on " + format_date(day) +
                                " is at the edge of the strikes of the filtered chain: the right strike may have been left out");
                obstacle = parityGap(contract, tm);
                return {contract, tm, deltaChosen};
            }

            void record()
            {
                result_.dates.push_back(today());
                result_.cash.push_back(cash_);
                result_.options_value.push_back(optionsValue());
                result_.underlying_value.push_back(underlyingValue());
                result_.underlying_quantity.push_back(units_);
                result_.equity.push_back(cash_ + optionsValue() + underlyingValue());
                result_.collateral.push_back(collateral());
            }
        };

    } // namespace

    std::string option_event_name(OptionEvent event)
    {
        switch (event)
        {
            case OptionEvent::Opened:
                return "opened";
            case OptionEvent::Closed:
                return "closed";
            case OptionEvent::RejectedNoQuote:
                return "rejected_no_quote";
            case OptionEvent::Settled:
                return "settled";
            case OptionEvent::UnderlyingTraded:
                return "underlying_traded";
            case OptionEvent::Assigned:
                return "assigned";
            case OptionEvent::AssignedEarly:
                return "assigned_early";
        }
        return "unknown";
    }

    std::string unusable_reason_name(UnusableReason reason)
    {
        switch (reason)
        {
            case UnusableReason::NoTerms:
                return "no_forward";
            case UnusableReason::NoQuote:
                return "no_quote";
            case UnusableReason::ParityGap:
                return "parity";
            case UnusableReason::BadForward:
                return "forward_off_parity";
            case UnusableReason::NoClose:
                return "no_close";
        }
        return "unknown";
    }

    std::string unusable_action_name(UnusableAction action)
    {
        switch (action)
        {
            case UnusableAction::MarkedAtMid:
                return "marked_at_mid";
            case UnusableAction::MarkedByModel:
                return "marked_by_model";
            case UnusableAction::MarkedOnIndex:
                return "marked_on_index";
            case UnusableAction::MarkCarried:
                return "mark_carried";
            case UnusableAction::OpeningPostponed:
                return "opening_postponed";
            case UnusableAction::ClosingPostponed:
                return "closing_postponed";
        }
        return "unknown";
    }

    OptionStrategyResult run_option_strategy(const OptionUnderlying &underlying, const OptionChain &chain,
                                             const ExpiryTerms &terms, const FinalSettlements &settlements,
                                             const OptionStrategySpec &spec, const RunControl &control)
    {
        validate(underlying, chain, terms, settlements, spec);
        return Run(underlying, chain, terms, settlements, spec, control).run();
    }

} // namespace quantBacktest
