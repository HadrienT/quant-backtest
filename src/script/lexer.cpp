#include "lexer.hpp"

#include <cstdio>

namespace quantBacktest::script
{

    namespace
    {

        bool isDigit(char c) noexcept
        {
            return c >= '0' && c <= '9';
        }

        bool isLetter(char c) noexcept
        {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        }

        class Lexer
        {
          public:
            explicit Lexer(std::string_view text)
                : text_(text) {}

            std::vector<Token> run()
            {
                std::vector<Token> tokens;
                while (true)
                {
                    skipBlanks();
                    Token token;
                    token.at = {line_, column()};
                    if (offset_ >= text_.size())
                    {
                        token.kind = TokenKind::End;
                        tokens.push_back(std::move(token));
                        return tokens;
                    }
                    const char c = text_[offset_];
                    if (c == '\n')
                    {
                        token.kind = TokenKind::Newline;
                        advance();
                        ++line_;
                        lineStart_ = offset_;
                    }
                    else if (isDigit(c))
                    {
                        number(token);
                    }
                    else if (isLetter(c))
                    {
                        token.kind = TokenKind::Identifier;
                        while (offset_ < text_.size() && (isLetter(text_[offset_]) || isDigit(text_[offset_])))
                        {
                            token.text += text_[offset_];
                            advance();
                        }
                    }
                    else if (c == '"')
                    {
                        string(token);
                    }
                    else
                    {
                        punctuation(token, c);
                    }
                    tokens.push_back(std::move(token));
                }
            }

          private:
            std::size_t column() const noexcept { return offset_ - lineStart_ + 1; }

            void advance() noexcept { ++offset_; }

            char peek(std::size_t ahead = 0) const noexcept { return offset_ + ahead < text_.size() ? text_[offset_ + ahead] : '\0'; }

            void skipBlanks() noexcept
            {
                while (offset_ < text_.size())
                {
                    const char c = text_[offset_];
                    if (c == ' ' || c == '\t' || c == '\r')
                    {
                        advance();
                    }
                    else if (c == '#')
                    {
                        while (offset_ < text_.size() && text_[offset_] != '\n')
                        {
                            advance();
                        }
                    }
                    else
                    {
                        return;
                    }
                }
            }

            void number(Token &token)
            {
                token.kind = TokenKind::Number;
                while (isDigit(peek()))
                {
                    token.text += peek();
                    advance();
                }
                if (peek() == '.' && isDigit(peek(1)))
                {
                    token.text += '.';
                    advance();
                    while (isDigit(peek()))
                    {
                        token.text += peek();
                        advance();
                    }
                }
                if ((peek() == 'e' || peek() == 'E') && (isDigit(peek(1)) || ((peek(1) == '+' || peek(1) == '-') && isDigit(peek(2)))))
                {
                    token.text += 'e';
                    advance();
                    if (peek() == '+' || peek() == '-')
                    {
                        token.text += peek();
                        advance();
                    }
                    while (isDigit(peek()))
                    {
                        token.text += peek();
                        advance();
                    }
                }
                if (peek() == '%')
                {
                    token.unit = Unit::Percent;
                    advance();
                    return;
                }
                std::string unit;
                while (isLetter(peek()) || isDigit(peek()))
                {
                    unit += peek();
                    advance();
                }
                if (unit.empty())
                {
                    return;
                }
                if (unit == "bp")
                {
                    token.unit = Unit::BasisPoints;
                }
                else if (unit == "d")
                {
                    token.unit = Unit::Days;
                }
                else if (unit == "m")
                {
                    token.unit = Unit::Months;
                }
                else if (unit == "y")
                {
                    token.unit = Unit::Years;
                }
                else
                {
                    token.kind = TokenKind::Invalid;
                    token.text = "unknown unit '" + unit + "' after the number " + token.text +
                                 ": write % or bp for a fraction, d (trading days), m (months) or y (years) for a duration";
                }
            }

            void string(Token &token)
            {
                token.kind = TokenKind::String;
                advance();
                while (true)
                {
                    const char c = peek();
                    if (offset_ >= text_.size() || c == '\n')
                    {
                        token.kind = TokenKind::Invalid;
                        token.text = "the string is not closed: a string ends with \" on the same line";
                        return;
                    }
                    advance();
                    if (c == '"')
                    {
                        return;
                    }
                    if (c == '\\' && (peek() == '"' || peek() == '\\'))
                    {
                        token.text += peek();
                        advance();
                        continue;
                    }
                    token.text += c;
                }
            }

            void punctuation(Token &token, char c)
            {
                advance();
                switch (c)
                {
                    case '(':
                        token.kind = TokenKind::LeftParen;
                        return;
                    case ')':
                        token.kind = TokenKind::RightParen;
                        return;
                    case '[':
                        token.kind = TokenKind::LeftBracket;
                        return;
                    case ']':
                        token.kind = TokenKind::RightBracket;
                        return;
                    case ',':
                        token.kind = TokenKind::Comma;
                        return;
                    case '=':
                        token.kind = TokenKind::Equals;
                        return;
                    case '+':
                        token.kind = TokenKind::Plus;
                        return;
                    case '-':
                        token.kind = TokenKind::Minus;
                        return;
                    case '*':
                        token.kind = TokenKind::Star;
                        return;
                    case '/':
                        token.kind = TokenKind::Slash;
                        return;
                    case '<':
                        token.kind = TokenKind::Less;
                        if (peek() == '=')
                        {
                            advance();
                            token.kind = TokenKind::LessEqual;
                        }
                        return;
                    case '>':
                        token.kind = TokenKind::Greater;
                        if (peek() == '=')
                        {
                            advance();
                            token.kind = TokenKind::GreaterEqual;
                        }
                        return;
                    default:
                        break;
                }
                token.kind = TokenKind::Invalid;
                const unsigned char u = static_cast<unsigned char>(c);
                if (u >= 0x20 && u < 0x7f)
                {
                    token.text = std::string("unexpected character '") + c + "'";
                }
                else
                {
                    char code[8];
                    std::snprintf(code, sizeof(code), "0x%02x", u);
                    token.text = std::string("unexpected byte ") + code + ": outside its strings and comments, a script is plain ASCII";
                }
            }

            std::string_view text_;
            std::size_t offset_ = 0;
            std::size_t line_ = 1;
            std::size_t lineStart_ = 0;
        };

    } // namespace

    std::vector<Token> tokenize(std::string_view text)
    {
        return Lexer(text).run();
    }

    std::string describe(const Token &token)
    {
        switch (token.kind)
        {
            case TokenKind::Identifier:
                return "'" + token.text + "'";
            case TokenKind::Number:
                return "the number " + token.text;
            case TokenKind::String:
                return "a string";
            case TokenKind::LeftParen:
                return "'('";
            case TokenKind::RightParen:
                return "')'";
            case TokenKind::LeftBracket:
                return "'['";
            case TokenKind::RightBracket:
                return "']'";
            case TokenKind::Comma:
                return "','";
            case TokenKind::Equals:
                return "'='";
            case TokenKind::Plus:
                return "'+'";
            case TokenKind::Minus:
                return "'-'";
            case TokenKind::Star:
                return "'*'";
            case TokenKind::Slash:
                return "'/'";
            case TokenKind::Less:
                return "'<'";
            case TokenKind::LessEqual:
                return "'<='";
            case TokenKind::Greater:
                return "'>'";
            case TokenKind::GreaterEqual:
                return "'>='";
            case TokenKind::Newline:
                return "the end of the line";
            case TokenKind::End:
                return "the end of the script";
            case TokenKind::Invalid:
                return "an invalid token";
        }
        return "a token";
    }

} // namespace quantBacktest::script
