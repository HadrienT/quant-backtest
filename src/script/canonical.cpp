#include "quantBacktest/script/program.hpp"
#include "quantBacktest/script/strategy_script.hpp"

#include "quantBacktest/core/fingerprint.hpp"

#include <algorithm>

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

    namespace
    {

        void declarations(std::string &out, std::vector<Declared> list)
        {
            // Declarations are definitions: their order in the script does
            // not change what the script means.
            std::sort(list.begin(), list.end(), [](const Declared &a, const Declared &b)
                      { return a.name < b.name; });
            out += '[';
            for (std::size_t k = 0; k < list.size(); ++k)
            {
                out += k == 0 ? "{\"expression\":" : ",{\"expression\":";
                write(out, list[k].expression);
                out += ",\"name\":";
                quote(out, list[k].name);
                out += '}';
            }
            out += ']';
        }

        void nodes(std::string &out, const std::vector<Node> &list)
        {
            out += '[';
            for (std::size_t k = 0; k < list.size(); ++k)
            {
                if (k > 0)
                {
                    out += ',';
                }
                write(out, list[k]);
            }
            out += ']';
        }

        // A script over options (B18): its own keys, so that the canonical form
        // of a script over assets is the one it always had.
        std::string optionText(const Program &program, bool title)
        {
            const OptionLines &o = *program.options;
            std::string out = "{\"contract\":";
            write(out, o.contract);
            out += ",\"costs\":";
            nodes(out, program.costs);
            out += ",\"hedge\":";
            write(out, o.hedge);
            out += ",\"language\":" + std::to_string(kLanguageVersion);
            out += ",\"schedule\":";
            write(out, o.schedule);
            out += ",\"side\":";
            quote(out, o.side);
            out += ",\"size\":";
            write(out, o.size);
            if (title)
            {
                out += ",\"title\":";
                quote(out, program.title);
            }
            out += ",\"underlying\":";
            quote(out, o.underlying);
            out += '}';
            return out;
        }

        std::string canonicalText(const Program &program, bool title)
        {
            if (program.options)
            {
                return optionText(program, title);
            }
            std::string out = "{\"costs\":";
            nodes(out, program.costs);
            out += ",\"language\":" + std::to_string(kLanguageVersion);
            out += ",\"on_undefined\":";
            quote(out, program.on_undefined);
            out += ",\"overlays\":";
            nodes(out, program.overlays);
            out += ",\"portfolio\":";
            write(out, program.portfolio);
            out += ",\"schedule\":";
            write(out, program.schedule);
            out += ",\"scores\":";
            declarations(out, program.scores);
            out += ",\"signals\":";
            declarations(out, program.signals);
            if (title)
            {
                out += ",\"title\":";
                quote(out, program.title);
            }
            out += ",\"universe\":";
            quote(out, program.universe);
            out += '}';
            return out;
        }

    } // namespace

    std::string canonical(const Program &program)
    {
        return canonicalText(program, true);
    }

    std::string fingerprint(const Program &program)
    {
        const std::string text = canonicalText(program, false);
        Fingerprint hash;
        hash.update(text.data(), text.size());
        return hash.hex();
    }

    Validation validate(std::string_view text, const CheckOptions &options)
    {
        Validation out;
        CheckResult checked = compile(text, options);
        out.errors = std::move(checked.errors);
        if (!checked.program)
        {
            return out;
        }
        out.ok = true;
        out.canonical = canonical(*checked.program);
        out.fingerprint = fingerprint(*checked.program);
        out.read_back = read_back(*checked.program);
        out.program = std::move(checked.program);
        return out;
    }

} // namespace quantBacktest::script
