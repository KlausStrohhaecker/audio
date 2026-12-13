#include "tda.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

namespace tda
{
  namespace
  {
    __extension__ using u128 = unsigned __int128;

    int bitWidth(u128 v) noexcept
    {
      auto const hi = static_cast<std::uint64_t>(v >> 64);
      return hi ? 64 + std::bit_width(hi) : std::bit_width(static_cast<std::uint64_t>(v));
    }

    // num / den rounded to nearest, ties to even (den > 0)
    i128 divRoundEven(i128 num, i128 den) noexcept
    {
      i128 q = num / den;  // truncated toward zero
      i128 r = num % den;  // same sign as num
      if (r < 0)
      {
        q -= 1;
        r += den;
      }
      // now num = q*den + r with 0 <= r < den; round the fraction r/den
      if (2 * r > den || (2 * r == den && (q & 1)))
        q += 1;
      return q;
    }

    // num / den * 2^exp2, correctly rounded (to nearest, ties to even) to T (float or double); den > 0.
    // Uses a 64-bit quotient with a sticky bit: bits beyond 2 + the mantissa width only decide inexactness.
    template <class T>
    T ratioToFloat(i128 num, std::uint64_t den, int exp2) noexcept
    {
      if (num == 0)
        return T { 0 };
      bool const neg = num < 0;
      u128 const u   = neg ? u128 { 0 } - static_cast<u128>(num) : static_cast<u128>(num);
      int const  k   = 63 - (bitWidth(u) - std::bit_width(den));  // quotient u * 2^k / den in [2^62, 2^64)
      u128       q, r;
      if (k >= 0)  // u * 2^k < 2^(63 + bitWidth(den)) <= 2^127
      {
        q = (u << k) / den;
        r = (u << k) % den;
      }
      else
      {
        u128 const d = u128 { den } << -k;
        q            = u / d;
        r            = u % d;
      }
      auto const m = static_cast<std::uint64_t>(q) | (r != 0 ? 1u : 0u);
      T const    v = std::ldexp(static_cast<T>(m), exp2 - k);  // u64 -> T rounds to nearest even; ldexp is exact
      return neg ? -v : v;
    }
  }

  void Averager::Compensated::add(double x) noexcept
  {
    double const t = sum + x;
    comp += std::abs(sum) >= std::abs(x) ? (sum - t) + x : (x - t) + sum;
    sum = t;
  }

  Averager::Averager(Config const &config)
      : config_(config)
  {
    if (config.blockSize == 0)
      throw std::invalid_argument("block size must be > 0");
    if (config.channels == 0)
      throw std::invalid_argument("channel count must be > 0");
    if (config.inputBits > 32)
      throw std::invalid_argument(std::format("input word size {} bits not supported (1..32, 0: float)", config.inputBits));
    if (config.blockSize > std::numeric_limits<std::size_t>::max() / config.channels)
      throw std::invalid_argument(std::format("block of {} frames x {} channels is too large for this system", config.blockSize,
                                              config.channels));

    n_    = config.blockSize * config.channels;
    mean_ = std::make_unique_for_overwrite<double[]>(n_);
    m2_   = std::make_unique_for_overwrite<double[]>(n_);
    if (exact())
      sumInt_ = std::make_unique_for_overwrite<i128[]>(n_);
    else
    {
      sum_  = std::make_unique_for_overwrite<double[]>(n_);
      comp_ = std::make_unique_for_overwrite<double[]>(n_);
    }
    m2Total_.resize(config.channels);
    ms2Total_.resize(config.channels);
    startBlock();
  }

  void Averager::reset() noexcept  // O(channels): the per-position values are overwritten by the next first block
  {
    pos_            = 0;
    blocks_         = 0;
    skipped_        = 0;
    pausedBlocks_   = 0;
    pauseRequested_ = false;
    std::ranges::fill(m2Total_, Compensated {});
    std::ranges::fill(ms2Total_, Compensated {});
    startBlock();
  }

  void Averager::pause(bool on) noexcept
  {
    pauseRequested_ = on;
    if (pos_ == 0)
      startBlock();
  }

  void Averager::add(std::span<std::int64_t const> interleaved)
  {
    if (!exact())
      throw std::logic_error("integer samples added to a float averager");
    addSamples(interleaved);
  }

  void Averager::add(std::span<double const> interleaved)
  {
    if (exact())
      throw std::logic_error("float samples added to an integer averager");
    addSamples(interleaved);
  }

  template <class T>
  void Averager::addSamples(std::span<T const> interleaved)
  {
    if (interleaved.size() % config_.channels)
      throw std::invalid_argument("sample count is not a multiple of the channel count");
    while (!interleaved.empty())
    {
      std::size_t const take = std::min(n_ - pos_, interleaved.size());
      if (active_)
        accumulate(interleaved.data(), take);
      interleaved = interleaved.subspan(take);
      if ((pos_ += take) == n_)
      {
        pos_ = 0;
        if (active_)
          ++blocks_;
        else if (skipping())
          ++skipped_;
        else
          ++pausedBlocks_;
        startBlock();
      }
    }
  }

  // adds values at value indices [pos_, pos_ + count) of the current block, the (blocks_ + 1)th at each;
  // the first block initializes the per-position values
  template <class T>
  void Averager::accumulate(T const *src, std::size_t count) noexcept
  {
    bool const     first    = blocks_ == 0;
    double const   n        = static_cast<double>(blocks_ + 1);
    unsigned const channels = config_.channels;
    double const   lsb      = std::ldexp(1.0, 1 - static_cast<int>(config_.inputBits));  // integer: full scale units
    unsigned       c        = static_cast<unsigned>(pos_ % channels);
    for (std::size_t k = 0; k < count; ++k)
    {
      std::size_t const i = pos_ + k;
      double            x;
      if constexpr (std::is_same_v<T, double>)
      {
        x = src[k];
        if (first)
        {
          sum_[i]  = x;
          comp_[i] = 0;
        }
        else
        {
          double const t = sum_[i] + x;
          comp_[i] += std::abs(sum_[i]) >= std::abs(x) ? (sum_[i] - t) + x : (x - t) + sum_[i];
          sum_[i] = t;
        }
      }
      else
      {
        sumInt_[i] = first ? i128 { src[k] } : sumInt_[i] + src[k];
        x          = static_cast<double>(src[k]) * lsb;
      }

      // Welford update, and the per-channel totals the noise estimate needs
      if (first)
      {
        mean_[i] = x;
        m2_[i]   = 0;
        ms2Total_[c].add(x * x);
      }
      else
      {
        double const old = mean_[i];
        double const d   = x - old;
        double const m   = old + d / n;
        double const inc = d * (x - m);
        mean_[i]         = m;
        m2_[i] += inc;
        m2Total_[c].add(inc);
        ms2Total_[c].add(m * m - old * old);
      }
      if (++c == channels)
        c = 0;
    }
  }

  void Averager::checkAverage(std::size_t first, std::size_t size) const
  {
    if (blocks_ == 0)
      throw std::logic_error("no complete block to average");
    if (first > n_ || size > n_ - first)
      throw std::invalid_argument("output range exceeds blockSize * channels");
  }

  void Averager::average(std::span<std::int64_t> out, unsigned outBits, std::size_t first) const
  {
    checkAverage(first, out.size());
    if (!exact())
      throw std::logic_error("integer average of a float averager");
    if (outBits < 1 || outBits > 32)
      throw std::invalid_argument(std::format("output word size {} bits not supported (1..32)", outBits));

    // sum * 2^d / count, rounded once; |sum| < 2^31 * count and d <= 31, so nothing overflows
    int const d = static_cast<int>(outBits) - static_cast<int>(config_.inputBits);
    for (std::size_t i = 0; i < out.size(); ++i)
    {
      i128 const den = static_cast<i128>(count(first + i)) << (d < 0 ? -d : 0);
      out[i]         = static_cast<std::int64_t>(divRoundEven(sumInt_[first + i] << (d > 0 ? d : 0), den));
    }
  }

  template <class T>
  void Averager::averageFloat(std::span<T> out, std::size_t first) const
  {
    checkAverage(first, out.size());
    if (exact())
    {
      int const e = 1 - static_cast<int>(config_.inputBits);  // sum / (blocks * 2^(bits-1))
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = ratioToFloat<T>(sumInt_[first + i], count(first + i), e);
    }
    else
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<T>((sum_[first + i] + comp_[first + i]) / static_cast<double>(count(first + i)));
  }

  void Averager::average(std::span<double> out, std::size_t first) const
  {
    averageFloat(out, first);
  }

  void Averager::average(std::span<float> out, std::size_t first) const
  {
    averageFloat(out, first);
  }

  std::vector<NoiseEstimate> Averager::noise() const
  {
    std::vector<NoiseEstimate> result;
    if (blocks_ < 2)
      return result;
    // values per channel: blocks_ per position, plus the frames of the incomplete block
    double const size   = static_cast<double>(config_.blockSize);
    double const values = static_cast<double>(blocks_) * size + static_cast<double>(active_ ? pos_ / config_.channels : 0);
    double const n      = values / size;  // mean # of values per position
    for (unsigned c = 0; c < config_.channels; ++c)
    {
      double const noise    = std::max(0.0, m2Total_[c].value()) / (values - size);  // sum of (count - 1) over positions
      double const residual = noise / n;
      result.push_back({ noise, residual, std::max(0.0, ms2Total_[c].value() / size - residual) });
    }
    return result;
  }

  double Averager::noiseReductionDb(std::uint64_t n) noexcept
  {
    return 10 * std::log10(static_cast<double>(n));
  }
}
