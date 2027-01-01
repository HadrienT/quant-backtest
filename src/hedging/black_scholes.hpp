#ifndef QUANTBACKTEST_HEDGING_BLACK_SCHOLES_HPP
#define QUANTBACKTEST_HEDGING_BLACK_SCHOLES_HPP

// Private to hedging/: the Black-Scholes value and Greeks of one option, the
// operation a hedging run repeats the most.

#include "quantBacktest/hedging/hedging_backtest.hpp"

#include <limits>

namespace quantBacktest
{

    struct BlackScholesValue
    {
        Real price = 0.0;
        Real delta = 0.0;
        Real gamma = 0.0;
        Real vega = 0.0;  ///< per unit of volatility
        Real theta = 0.0; ///< per year
    };

    /// By quantModeling: the definition, and what black_scholes() is tested
    /// against. It builds an instrument, a model and an engine for each call.
    BlackScholesValue library_black_scholes(const SimulatedWorld &world, const HedgedOption &option, Real spot, Real ttm, Real volatility);

    /// The same numbers to rounding, from the closed form written here (Hull,
    /// "Options, Futures, and Other Derivatives", 11th edition, sections 17.4 and
    /// 19.4 to 19.8), some twenty times faster (blueprint/decisions.md, ADR-033).
    /// Where the formula has no value, without volatility or time, the library's.
    BlackScholesValue black_scholes(const SimulatedWorld &world, const HedgedOption &option, Real spot, Real ttm, Real volatility);

} // namespace quantBacktest

#endif
