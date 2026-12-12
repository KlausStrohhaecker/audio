#pragma once

// Requantization of exact integer convolution results: x * 2^-shift, rounded, saturated to int64.

#include "convolver.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace conv
{
  enum class Rounding : std::uint8_t
  {
    Even,   // to nearest, ties to even (unbiased)
    Up,     // to nearest, ties toward +infinity: floor(x / 2^s + 1/2)
    Floor,  // plain arithmetic right shift (biased by -1/2 LSB)
  };

  inline std::optional<Rounding> parseRounding(std::string_view s) noexcept
  {
    if (s == "even")
      return Rounding::Even;
    if (s == "up")
      return Rounding::Up;
    if (s == "floor")
      return Rounding::Floor;
    return std::nullopt;
  }

  inline std::string_view name(Rounding r) noexcept
  {
    switch (r)
    {
      case Rounding::Even:
        return "even";
      case Rounding::Up:
        return "up";
      case Rounding::Floor:
        return "floor";
    }
    return "?";
  }

  // two's complement interpretation of a wrapped-around unsigned result (modular conversion, C++20)
  constexpr i128 toSigned(std::uint64_t v) noexcept
  {
    return static_cast<std::int64_t>(v);
  }
  constexpr i128 toSigned(u128 v) noexcept
  {
    return static_cast<i128>(v);
  }

  // valid shifts: right shifts up to 120 bits, left shifts up to 63 bits
  inline constexpr int kMinShift = -63;
  inline constexpr int kMaxShift = 120;

  // x * 2^-shift, rounded as requested, saturated to the int64 range. shift < 0 is an exact left shift.
  constexpr std::int64_t requantize(i128 x, int shift, Rounding rounding) noexcept
  {
    constexpr i128 lo = std::numeric_limits<std::int64_t>::min();
    constexpr i128 hi = std::numeric_limits<std::int64_t>::max();
    i128           q;
    if (shift <= 0)
    {
      i128 const limit = i128 { 1 } << (63 + shift);  // |x| below this does not overflow int64 when shifted
      if (x >= limit)
        return static_cast<std::int64_t>(hi);
      if (x < -limit)
        return static_cast<std::int64_t>(lo);
      q = x * (i128 { 1 } << -shift);
    }
    else
    {
      q                = x >> shift;  // floor
      i128 const rem   = x - q * (i128 { 1 } << shift);
      i128 const half  = i128 { 1 } << (shift - 1);
      bool const round = rounding == Rounding::Up ? rem >= half : rounding == Rounding::Even ? (rem > half || (rem == half && (q & 1)))
                                                                                             : false;
      q += round ? 1 : 0;
    }
    return static_cast<std::int64_t>(q < lo ? lo : q > hi ? hi
                                                          : q);
  }

  // smallest shift for which all values in [minValue, maxValue] requantize into a 'bits'-bit signed word
  constexpr int minimalShift(i128 minValue, i128 maxValue, unsigned bits, Rounding rounding) noexcept
  {
    std::int64_t const top = (std::int64_t { 1 } << (bits - 1)) - 1;
    for (int s = kMinShift; s < kMaxShift; ++s)
      if (requantize(maxValue, s, rounding) <= top && requantize(minValue, s, rounding) >= -top - 1)
        return s;
    return kMaxShift;
  }
}
