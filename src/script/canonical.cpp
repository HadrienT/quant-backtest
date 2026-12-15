#include "quantBacktest/script/program.hpp"

#include <charconv>
#include <cstdio>

namespace quantBacktest::script
{

    namespace
    {

        void quote(std::string &out, const std::string &text)
        {
            out += '"';
            for (const char c : text)
            {
                switch (c)
                {
                    case '"':
                        out += "\\\"";
                        break;
                    case '\\':
                        out += "\\\\";
                        break;
                    case '\n':
                        out += "\\n";
                        break;
                    case '\t':
                        out += "\\t";
                        break;
                    case '\r':
                        out += "\\r";
                        break;
                    default:
                        if (static_cast<unsigned char>(c) < 0x20)
                        {
                            char code[8];
                            std::snprintf(code, sizeof(code), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                            out += code;
                        }
                        else
                        {
                            out += c;
                        }
                }
            }
            out += '"';
        }

        void number(std::string &out, double value)
        {
            if (value == 0.0)
            {
                value = 0.0; // no negative zero
            }
            char buffer[64];
            const std::to_chars_result r = std::to_chars(buffer, buffer + sizeof(buffer), value);
            out.append(buffer, r.ptr);
        }

        const char *unitKey(Type type)
        {
            switch (type)
            {
                case Type::Fraction:
                    return "fraction";
                case Type::Days:
                    return "days";
                case Type::Months:
                    return "months";
                default:
                    return "number";
            }
        }

        void write(std::string &out, const Node &node)
        {
            switch (node.kind)
            {
                case Node::Kind::Number:
                    out += "{\"";
                    out += unitKey(node.type);
                    out += "\":";
                    number(out, node.number);
                    out += '}';
                    return;
                case Node::Kind::String:
                    out += "{\"string\":";
                    quote(out, node.text);
                    out += '}';
                    return;
                case Node::Kind::Keyword:
                    out += "{\"keyword\":";
                    quote(out, node.text);
                    out += '}';
                    return;
                case Node::Kind::Group:
                    out += "{\"group\":";
                    quote(out, node.text);
                    out += '}';
                    return;
                case Node::Kind::Reference:
                    out += "{\"ref\":";
                    quote(out, node.text);
                    out += '}';
                    return;
                case Node::Kind::Call:
                    out += "{\"args\":{";
                    for (std::size_t k = 0; k < node.arguments.size(); ++k)
                    {
                        if (k > 0)
                        {
                            out += ',';
                        }
                        quote(out, node.arguments[k].first);
                        out += ':';
                        write(out, node.arguments[k].second);
                    }
                    out += "},\"call\":";
                    quote(out, node.text);
                    out += '}';
                    return;
                case Node::Kind::Operator:
                    out += "{\"op\":";
                    quote(out, node.text);
                    out += ",\"operands\":[";
                    for (std::size_t k = 0; k < node.items.size(); ++k)
                    {
                        if (k > 0)
                        {
                            out += ',';
                        }
                        write(out, node.items[k]);
                    }
                    out += "]}";
                    return;
                case Node::Kind::List:
                    out += "{\"list\":[";
                    for (std::size_t k = 0; k < node.items.size(); ++k)
                    {
                        if (k > 0)
                        {
                            out += ',';
                        }
                        write(out, node.items[k]);
                    }
                    out += "]}";
                    return;
            }
        }

    } // namespace

    std::string to_json(const Node &node)
    {
        std::string out;
        write(out, node);
        return out;
    }

} // namespace quantBacktest::script
