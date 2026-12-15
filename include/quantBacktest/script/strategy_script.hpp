#ifndef QUANTBACKTEST_SCRIPT_STRATEGY_SCRIPT_HPP
#define QUANTBACKTEST_SCRIPT_STRATEGY_SCRIPT_HPP

#include "quantBacktest/script/program.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace quantBacktest::script
{

    /// The version of the language, written in the canonical form: a change of
    /// the canonical form of an existing script is a new version.
    inline constexpr int kLanguageVersion = 2;

    /// The program in canonical JSON (section 5 of the specification), its
    /// title included.
    std::string canonical(const Program &program);

    /// SHA-256 of the canonical form without the title: the identity of the
    /// strategy in the trial ledger, the audit and the live registry. Two
    /// scripts that differ in spacing, comments, the order of named
    /// arguments, the writing of `within`, or the order of commutative
    /// operands have the same.
    std::string fingerprint(const Program &program);

    /// What the program does, in plain words, generated from the canonical
    /// tree: every parameter it holds is named.
    std::string read_back(const Program &program);

    /// How a value of the canonical tree is written in the read-back: "10%",
    /// "5 bp", "63 trading days", "12 months", "\"mkt_rf\"". For a keyword,
    /// the words that say it, which depend on the operator and parameter.
    std::string words(const Node &value, std::string_view op = {}, std::string_view parameter = {});

    struct Validation
    {
        bool ok = false;
        std::vector<Diagnostic> errors;
        std::optional<Program> program;
        std::string canonical;
        std::string fingerprint;
        std::string read_back;
    };

    /// Parses, checks, and when the script is valid gives its canonical form,
    /// fingerprint and read-back. Never throws on any text.
    Validation validate(std::string_view text, const CheckOptions &options = {});

    /// The grammar of section 3 of the specification, in EBNF.
    const std::string &grammar_ebnf();

    /// One sentence of the evaluation set of the assistant, with the script
    /// that says it and that script's fingerprint (section 2).
    struct CorpusEntry
    {
        std::string sentence;
        std::string script;
        std::string fingerprint;
        /// The script sells short: it is checked, and run, with short
        /// selling allowed.
        bool allow_short = false;
        /// It borrows: checked, and run, with borrowing allowed.
        bool allow_borrowing = false;
    };

    const std::vector<CorpusEntry> &corpus();

} // namespace quantBacktest::script

#endif
