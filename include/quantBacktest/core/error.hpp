#ifndef QUANTBACKTEST_CORE_ERROR_HPP
#define QUANTBACKTEST_CORE_ERROR_HPP

#include <stdexcept>
#include <string>

namespace quantBacktest
{

    /// An input the engine cannot use. The message is in English and can be
    /// shown to the user as it is (docs/contract.md, section 3).
    class Error : public std::runtime_error
    {
      public:
        explicit Error(const std::string &message)
            : std::runtime_error(message) {}
    };

    /// A day on which the portfolio asked for does not exist: a maximum
    /// Sharpe ratio with no positive expected excess return, a neutrality
    /// with no solution, an empty leg (B13, section 4). The strategy may
    /// declare what the run does then; any other `Error` stops the run.
    class Undefined : public Error
    {
      public:
        explicit Undefined(const std::string &message)
            : Error(message) {}
    };

    /// The caller raised the cancellation signal of a long call.
    class Cancelled : public Error
    {
      public:
        Cancelled()
            : Error("the run was cancelled") {}
    };

} // namespace quantBacktest

#endif
