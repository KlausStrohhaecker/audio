#pragma once

// Counts with unit multipliers, for block sizes: "32ki" = 32768, "48k" = 48000, "1.5Mi" = 1572864.

#include <cstdint>
#include <optional>
#include <string_view>

namespace tda
{
  // <number>[<multiplier>]: a decimal number, optionally with a fraction, and a multiplier
  //   binary:  ki Ki = 2^10, Mi = 2^20, Gi = 2^30
  //   decimal: k K = 10^3,   M = 10^6,  G = 10^9
  // The result must be a whole number that fits in 64 bits; nullopt otherwise or on bad syntax.
  inline std::optional<std::uint64_t> parseCount(std::string_view s) noexcept
  {
    __extension__ using u128 = unsigned __int128;

    struct Multiplier
    {
      std::string_view suffix;
      std::uint64_t    value;
    };
    static constexpr Multiplier kMultipliers[] = {
      { "ki", 1ull << 10 },
      { "Ki", 1ull << 10 },
      { "Mi", 1ull << 20 },
      { "Gi", 1ull << 30 },
      { "k", 1000 },
      { "K", 1000 },
      { "M", 1000000 },
      { "G", 1000000000 },
    };
    std::uint64_t mult = 1;
    for (auto const &m : kMultipliers)  // two-letter suffixes first
      if (s.ends_with(m.suffix))
      {
        mult = m.value;
        s.remove_suffix(m.suffix.size());
        break;
      }

    // digits [. digits], at least one digit; at most 25 digits in all
    u128        num = 0, den = 1;
    std::size_t digits = 0;
    bool        point  = false;
    for (char ch : s)
    {
      if (ch == '.' && !point)
        point = true;
      else if (ch >= '0' && ch <= '9' && ++digits <= 25)
      {
        num = num * 10 + static_cast<unsigned>(ch - '0');
        if (point)
          den *= 10;
      }
      else
        return std::nullopt;
    }
    if (digits == 0 || digits > 25)
      return std::nullopt;

    // num / den * mult must be whole; num < 10^25 < 2^84 and mult < 2^30: the product fits u128
    u128 const total = num * mult;
    if (total % den != 0 || total / den > UINT64_MAX)
      return std::nullopt;
    return static_cast<std::uint64_t>(total / den);
  }
}
