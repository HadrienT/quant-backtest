#include "quantBacktest/core/types.hpp"

#include <chrono>
#include <cstdio>

namespace quantBacktest
{

    std::string format_date(Date date)
    {
        const std::chrono::year_month_day ymd{std::chrono::sys_days{std::chrono::days{date}}};
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%04d-%02u-%02u",
                      static_cast<int>(ymd.year()),
                      static_cast<unsigned>(ymd.month()),
                      static_cast<unsigned>(ymd.day()));
        return buffer;
    }

    std::optional<Date> parse_date(std::string_view text)
    {
        if (text.size() != 10 || text[4] != '-' || text[7] != '-')
        {
            return std::nullopt;
        }
        int parts[3] = {0, 0, 0};
        const std::size_t starts[3] = {0, 5, 8};
        const std::size_t lengths[3] = {4, 2, 2};
        for (int k = 0; k < 3; ++k)
        {
            for (std::size_t i = starts[k]; i < starts[k] + lengths[k]; ++i)
            {
                if (text[i] < '0' || text[i] > '9')
                {
                    return std::nullopt;
                }
                parts[k] = parts[k] * 10 + (text[i] - '0');
            }
        }
        const std::chrono::year_month_day ymd{std::chrono::year{parts[0]}, std::chrono::month{static_cast<unsigned>(parts[1])},
                                              std::chrono::day{static_cast<unsigned>(parts[2])}};
        if (!ymd.ok())
        {
            return std::nullopt;
        }
        return static_cast<Date>(std::chrono::sys_days{ymd}.time_since_epoch().count());
    }

} // namespace quantBacktest
