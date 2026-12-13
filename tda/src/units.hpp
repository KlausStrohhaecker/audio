#pragma once

// Counts with unit multipliers, for block sizes: "32ki" = 32768, "48k" = 48000, "1.5Mi" = 1572864.

#include <algorithm>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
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

  // The best block for a spectrum with an FFT of fftSize: the smallest whole number of signal periods
  // that is at least fftSize long (then the averaged output's lines are at most one FFT bin apart).
  // period > 0; nullopt if the result exceeds 64 bits.
  inline std::optional<std::uint64_t> blockForFft(std::uint64_t period, std::uint64_t fftSize) noexcept
  {
    std::uint64_t const periods = fftSize / period + (fftSize % period ? 1 : 0);
    if (periods == 0)
      return period;
    if (periods > UINT64_MAX / period)
      return std::nullopt;
    return periods * period;
  }

  // " (1 ms, 1000 Hz)": the duration and repetition frequency of a period of `frames` at `rate`; empty if rate is 0
  inline std::string periodText(std::uint64_t frames, std::uint32_t rate)
  {
    if (rate == 0 || frames == 0)
      return {};
    double const s  = static_cast<double>(frames) / rate;
    double const hz = static_cast<double>(rate) / static_cast<double>(frames);
    return s < 10 ? std::format(" ({:.4g} ms, {} Hz)", s * 1e3, hz) : std::format(" ({:.4g} s, {} Hz)", s, hz);
  }

  // A decimal number m / 10^decimals, keeping the number of decimals as written ("1000.20": m = 100020, 2)
  struct Decimal
  {
    std::uint64_t m;
    unsigned      decimals;
  };

  // "1000.20", or with the multiplier k: "1.5k" = 1500, "1.0002k" = 1000.2; at most 15 digits
  inline std::optional<Decimal> parseDecimal(std::string_view s, bool allowK = true) noexcept
  {
    unsigned shift = 0;
    if (allowK && s.ends_with("k"))
    {
      shift = 3;
      s.remove_suffix(1);
    }
    std::uint64_t num    = 0;
    unsigned      digits = 0, decimals = 0;
    bool          point = false;
    for (char ch : s)
    {
      if (ch == '.' && !point)
        point = true;
      else if (ch >= '0' && ch <= '9' && ++digits <= 15)
      {
        num = num * 10 + static_cast<unsigned>(ch - '0');
        decimals += point;
      }
      else
        return std::nullopt;
    }
    if (digits == 0 || digits > 15)
      return std::nullopt;
    for (; shift && decimals; --shift)  // the multiplier moves the point
      --decimals;
    for (; shift; --shift)
      num *= 10;
    return Decimal { num, decimals };
  }

  // the number with its decimals: { 100020, 2 } -> "1000.20"
  inline std::string decimalText(Decimal d)
  {
    std::string t = std::to_string(d.m);
    if (d.decimals == 0)
      return t;
    if (t.size() <= d.decimals)
      t.insert(0, d.decimals + 1 - t.size(), '0');
    t.insert(t.size() - d.decimals, ".");
    return t;
  }

  // The shortest block in which a tone repeats exactly: the tone at f Hz repeats after
  // frames = rate / f * cycles, for the smallest whole cycles giving whole frames.
  struct ToneBlock
  {
    std::uint64_t frames;  // the block
    std::uint64_t cycles;  // tone periods in the block
  };
  // nullopt for f = 0, rate = 0, or a block exceeding 64 bits
  inline std::optional<ToneBlock> blockForTone(Decimal f, std::uint32_t rate) noexcept
  {
    __extension__ using u128 = unsigned __int128;
    if (f.m == 0 || rate == 0)
      return std::nullopt;
    u128 den = 1;
    for (unsigned k = 0; k < f.decimals; ++k)
      den *= 10;
    u128 const a = f.m, b = den * rate;  // f = a / den; frames / cycles = b / a, reduced
    u128       x = a, y = b;
    while (y != 0)
    {
      u128 const t = x % y;
      x            = y;
      y            = t;
    }
    u128 const frames = b / x, cycles = a / x;
    if (frames > UINT64_MAX)
      return std::nullopt;
    return ToneBlock { static_cast<std::uint64_t>(frames), static_cast<std::uint64_t>(cycles) };
  }
  // the same from text, e.g. "1000.37" or "1.5k" (without the unit "Hz")
  inline std::optional<ToneBlock> blockForTone(std::string_view s, std::uint32_t rate) noexcept
  {
    auto const f = parseDecimal(s);
    return f ? blockForTone(*f, rate) : std::nullopt;
  }

  // How far a tone may be moved: a percentage ("1", "0.5%") or an absolute frequency ("0.5Hz")
  struct Deviation
  {
    Decimal value;
    bool    hz;
  };
  inline std::optional<Deviation> parseDeviation(std::string_view s) noexcept
  {
    bool hz = false;
    if (s.ends_with("Hz"))
    {
      hz = true;
      s.remove_suffix(2);
    }
    else if (s.ends_with("%"))
      s.remove_suffix(1);
    auto const d = parseDecimal(s, false);
    return d ? std::optional<Deviation> { Deviation { *d, hz } } : std::nullopt;
  }

  // The tone near f, with the same decimals and within the deviation, whose block is shortest: with an
  // FFT size, the block of whole tone periods that covers the FFT (blockForFft); without, the shortest
  // repeating block. Ties go to the tone nearest f.
  struct ToneChoice
  {
    Decimal       f;          // the tone to use
    ToneBlock     tone;       // its shortest repeating block
    std::uint64_t block;      // the block used: tone.frames, or covering the FFT
    Decimal       low, high;  // the band searched
  };
  inline constexpr std::uint64_t kMaxToneCandidates = 5'000'000;  // about a second of search
  // nullopt: no usable tone (also when the band has more than kMaxToneCandidates frequencies)
  inline std::optional<ToneChoice> chooseTone(Decimal f, std::uint32_t rate, Deviation dev, std::uint64_t fftSize) noexcept
  {
    __extension__ using u128 = unsigned __int128;
    if (f.m == 0 || rate == 0)
      return std::nullopt;
    u128 scale = 1;  // 10^f.decimals
    for (unsigned k = 0; k < f.decimals; ++k)
      scale *= 10;
    u128 devScale = 1;
    for (unsigned k = 0; k < dev.value.decimals; ++k)
      devScale *= 10;
    // the band half-width in units of the last decimal, rounded down
    u128 const delta = dev.hz ? u128 { dev.value.m } * scale / devScale : u128 { f.m } * dev.value.m / (devScale * 100);
    if (delta >= kMaxToneCandidates / 2)
      return std::nullopt;
    std::uint64_t const nyquist = static_cast<std::uint64_t>((scale * rate - 1) / 2);  // highest m below rate / 2
    std::uint64_t const lo      = f.m > delta ? f.m - static_cast<std::uint64_t>(delta) : 1;
    std::uint64_t const hi      = std::min<std::uint64_t>(f.m + static_cast<std::uint64_t>(delta), nyquist);

    std::optional<ToneChoice> best;
    std::uint64_t             bestDist = 0;
    for (std::uint64_t m = lo; m <= hi; ++m)
    {
      Decimal const c { m, f.decimals };
      auto const    t = blockForTone(c, rate);
      if (!t)
        continue;
      auto const block = fftSize ? blockForFft(t->frames, fftSize) : std::optional<std::uint64_t> { t->frames };
      if (!block)
        continue;
      std::uint64_t const dist = m > f.m ? m - f.m : f.m - m;
      if (!best || *block < best->block || (*block == best->block && dist < bestDist))
      {
        best     = ToneChoice { c, *t, *block, { lo, f.decimals }, { hi, f.decimals } };
        bestDist = dist;
      }
    }
    return best;
  }
}
