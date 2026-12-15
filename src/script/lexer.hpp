#ifndef QUANTBACKTEST_SRC_SCRIPT_LEXER_HPP
#define QUANTBACKTEST_SRC_SCRIPT_LEXER_HPP

#include "quantBacktest/script/syntax.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace quantBacktest::script
{

    enum class TokenKind
    {
        Identifier,
        Number,
        String,
        LeftParen,
        RightParen,
        LeftBracket,
        RightBracket,
        Comma,
        Equals,
        Plus,
        Minus,
        Star,
        Slash,
        Less,
        LessEqual,
        Greater,
        GreaterEqual,
        Newline,
        End,
        /// A character or a literal the language does not have: `text` holds
        /// the message.
        Invalid,
    };

    struct Token
    {
        TokenKind kind = TokenKind::End;
        Position at;
        /// The name, the digits, the content of a string, or the message.
        std::string text;
        Unit unit = Unit::None;
    };

    /// Cuts the text into tokens; the last one is `End`. Never throws.
    std::vector<Token> tokenize(std::string_view text);

    /// "identifier", "'('", ...: how a token is named in a message.
    std::string describe(const Token &token);

} // namespace quantBacktest::script

#endif
