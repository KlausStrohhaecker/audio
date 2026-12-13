// Checks the time-domain averager: exact integer averaging against a naive reference, rounding ties,
// bit-depth scaling, correctly rounded float/double output, chunked feeding with skipped blocks and a
// trailing partial block, float input, the noise estimate and argument checks.

#include "tda.hpp"
#include "units.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <limits>
#include <numbers>
#include <optional>
#include <string_view>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  int failures = 0;

  void check(bool ok, std::string const &what)
  {
    if (!ok)
    {
      ++failures;
      std::printf("FAIL: %s\n", what.c_str());
    }
  }

  template <class F>
  bool throws(F &&f)
  {
    try
    {
      f();
    }
    catch (std::exception const &)
    {
      return true;
    }
    return false;
  }

  // ties to even on .5, for integer and bit-depth conversion
  void testRounding()
  {
    tda::Averager                   avg({ .blockSize = 4, .channels = 1, .inputBits = 16 });
    std::vector<std::int64_t> const a { 0, 1, 0, -1 }, b { 1, 2, -1, -2 };  // sums 1 3 -1 -3 -> /2: .5 1.5 -.5 -1.5
    avg.add(a);
    avg.add(b);
    std::vector<std::int64_t> out(4);
    avg.average(out, 16);
    check(out == std::vector<std::int64_t> { 0, 2, 0, -2 }, "ties to even");

    avg.average(out, 24);  // * 256 / 2: exact
    check(out == std::vector<std::int64_t> { 128, 384, -128, -384 }, "16 -> 24 bit");

    avg.average(out, 15);  // / 4: .25 .75 -.25 -.75
    check(out == std::vector<std::int64_t> { 0, 1, 0, -1 }, "16 -> 15 bit");
  }

  // float output is rounded once from the exact sum
  void testFloatRounding(std::mt19937_64 &rng)
  {
    // exact ties at float precision: 0.5 + 2^-25 -> 0.5 (even), 0.5 + 3 * 2^-25 -> 0.5 + 2^-23
    {
      tda::Averager avg({ .blockSize = 2, .channels = 1, .inputBits = 32 });
      avg.add(std::vector<std::int64_t> { (1 << 30) + 64, (1 << 30) + 192 });
      std::vector<float> f(2);
      avg.average(f);
      check(f[0] == 0.5f && f[1] == 0.5f + std::ldexp(1.0f, -23), "float ties to even");
      std::vector<double> d(2);
      avg.average(d);
      check(d[0] == 0.5 + std::ldexp(1.0, -25), "double exact");
    }

    // where the sum and the divisor are exact in T, IEEE division is the correctly rounded reference
    for (unsigned bits : { 8u, 16u, 24u, 32u })
      for (std::uint64_t blocks : { 1u, 3u, 7u, 100u, 999u })
      {
        tda::Averager                               avg({ .blockSize = 64, .channels = 1, .inputBits = bits });
        std::uniform_int_distribution<std::int64_t> dist(-(std::int64_t { 1 } << (bits - 1)), (std::int64_t { 1 } << (bits - 1)) - 1);
        std::vector<std::int64_t>                   block(64), sum(64);
        for (std::uint64_t b = 0; b < blocks; ++b)
        {
          std::ranges::generate(block, [&]
                                { return dist(rng); });
          for (std::size_t i = 0; i < 64; ++i)
            sum[i] += block[i];
          avg.add(block);
        }
        std::vector<double> d(64);
        std::vector<float>  f(64);
        avg.average(d);
        avg.average(f);
        double const den = static_cast<double>(blocks) * std::ldexp(1.0, static_cast<int>(bits) - 1);
        for (std::size_t i = 0; i < 64; ++i)
        {
          check(d[i] == static_cast<double>(sum[i]) / den, std::format("double rounding, {} bits, {} blocks", bits, blocks));
          if (std::abs(sum[i]) < (1 << 24) && den < (1 << 24))
            check(f[i] == static_cast<float>(sum[i]) / static_cast<float>(den), std::format("float rounding, {} bits, {} blocks", bits, blocks));
        }
      }
  }

  std::int64_t roundEven(std::int64_t num, std::int64_t den)  // num / den, to nearest, ties to even
  {
    std::int64_t q = num / den, r = num % den;
    if (r < 0)
    {
      --q;
      r += den;
    }
    return 2 * r > den || (2 * r == den && (q & 1)) ? q + 1 : q;
  }

  // chunks of any size, skipped blocks and an incomplete block give the naive result
  void testChunks(std::mt19937_64 &rng)
  {
    std::size_t const                           size = 37, skip = 2, blocks = 11;
    unsigned const                              channels = 3;
    std::size_t const                           n        = size * channels;
    std::vector<std::int64_t>                   data((skip + blocks) * n + 5 * channels);
    std::uniform_int_distribution<std::int64_t> dist(-32768, 32767);
    std::ranges::generate(data, [&]
                          { return dist(rng); });

    // reference: every value after the skipped blocks, including the 5 frames of the incomplete block
    std::vector<std::int64_t> ref(n), count(n);
    for (std::size_t j = skip * n; j < data.size(); ++j)
    {
      ref[j % n] += data[j];
      ++count[j % n];
    }
    for (std::size_t i = 0; i < n; ++i)
      ref[i] = roundEven(ref[i], count[i]);

    for (std::size_t maxChunk : { std::size_t { 1 }, std::size_t { 7 }, n, n + 1, data.size() / channels })
    {
      tda::Averager                              avg({ .blockSize = size, .channels = channels, .inputBits = 16, .skipBlocks = skip });
      std::uniform_int_distribution<std::size_t> chunk(1, maxChunk);
      for (std::size_t pos = 0; pos < data.size();)
      {
        std::size_t const len = std::min(chunk(rng) * channels, data.size() - pos);
        avg.add(std::span<std::int64_t const>(data).subspan(pos, len));
        pos += len;
      }
      std::vector<std::int64_t> out(n);
      avg.average(out, 16);
      check(avg.blocks() == blocks && avg.skipped() == skip && avg.pendingFrames() == 5, std::format("block counts, chunks <= {}", maxChunk));
      check(out == ref, std::format("chunked average, chunks <= {}", maxChunk));

      // reset() and the same data again give the same result
      avg.reset();
      check(avg.blocks() == 0 && avg.skipped() == 0 && avg.pendingFrames() == 0, "reset counters");
      avg.add(data);
      std::vector<std::int64_t> again(n);
      avg.average(again, 16);
      check(again == ref, "average after reset");

      // reset() and different data: nothing of the previous run is left
      std::vector<std::int64_t> negated(data.size()), negRef(n), negOut(n);
      std::ranges::transform(data, negated.begin(), [](std::int64_t v)
                             { return -v - 1; });  // stays within 16 bits
      std::ranges::transform(ref, negRef.begin(), [](std::int64_t)
                             { return 0; });
      avg.reset();
      avg.add(negated);
      avg.average(negOut, 16);
      for (std::size_t i = 0; i < n; ++i)  // -(v+1) averaged = -(avg(v) + 1) before rounding
      {
        std::int64_t num = 0, cnt = 0;
        for (std::size_t j = skip * n + i; j < data.size(); j += n, ++cnt)
          num += negated[j];
        negRef[i] = roundEven(num, cnt);
      }
      check(negOut == negRef, "average after reset with different data");
      avg.reset();
      avg.add(data);

      // any part of the block equals the same part of the whole block
      std::vector<std::int64_t> part(10);
      std::vector<double>       whole(n), partD(10);
      avg.average(whole);
      for (std::size_t first : { std::size_t { 0 }, std::size_t { 17 }, n - 10 })
      {
        avg.average(part, 16, first);
        avg.average(partD, first);
        check(std::equal(part.begin(), part.end(), out.begin() + static_cast<std::ptrdiff_t>(first)) && std::equal(partD.begin(), partD.end(), whole.begin() + static_cast<std::ptrdiff_t>(first)),
              std::format("partial average from {}", first));
      }
    }
  }

  void testFloatInput()
  {
    tda::Averager avg({ .blockSize = 3, .channels = 1 });
    avg.add(std::vector<double> { 0.1, -0.5, 1e-20 });
    avg.add(std::vector<double> { 0.2, 0.25, 1.0 });
    avg.add(std::vector<double> { 0.3, 0.0, -1.0 });
    std::vector<double> out(3);
    avg.average(out);
    check(std::abs(out[0] - 0.2) < 1e-16 && out[1] == -0.25 / 3 && out[2] == 1e-20 / 3, "float input average (compensated)");
  }

  // white noise of known power on a periodic signal
  void testNoise(std::mt19937_64 &rng)
  {
    std::size_t const        size = 500, blocks = 200;
    double const             sigma = 0.01, amp = 0.5;
    std::normal_distribution noise(0.0, sigma);
    tda::Averager            avg({ .blockSize = size, .channels = 1 });
    std::vector<double>      block(size);
    for (std::size_t b = 0; b < blocks; ++b)
    {
      for (std::size_t i = 0; i < size; ++i)
        block[i] = amp * std::sin(2 * std::numbers::pi * static_cast<double>(i) / size) + noise(rng);
      avg.add(block);
    }
    auto const e = avg.noise();
    check(e.size() == 1, "noise estimate count");
    double const db = 10 * std::log10(e[0].inputNoise / (sigma * sigma));
    check(std::abs(db) < 0.1, std::format("input noise estimate off by {:.3f} dB", db));
    check(std::abs(e[0].residualNoise * blocks / e[0].inputNoise - 1) < 1e-12, "residual noise");
    check(std::abs(10 * std::log10(e[0].signal / (amp * amp / 2))) < 0.05, "signal estimate");
    check(std::abs(tda::Averager::noiseReductionDb(100) - 20) < 1e-12, "theoretical noise reduction");
  }

  // the running per-channel totals agree with a two-pass computation from the data, also mid-block;
  // frames added while skipping don't count
  void testNoiseTotals(std::mt19937_64 &rng)
  {
    std::size_t const        size = 50, channels = 2, skip = 1;
    std::normal_distribution noise(0.0, 0.05);
    std::vector<double>      data((skip + 6) * size * channels + 17 * channels);
    for (std::size_t j = 0; j < data.size(); ++j)
      data[j] = 0.3 * std::sin(2 * std::numbers::pi * 3 * static_cast<double>((j / channels) % size) / size + static_cast<double>(j % channels)) + noise(rng);

    for (std::size_t frames : { (skip + 6) * size, (skip + 6) * size + 17 })
    {
      tda::Averager avg({ .blockSize = size, .channels = static_cast<unsigned>(channels), .skipBlocks = skip });
      avg.add(std::span<double const>(data).first(frames * channels));
      auto const est = avg.noise();

      // two-pass: per position mean and squared deviations, over the values after the skipped block
      for (std::size_t c = 0; c < channels; ++c)
      {
        double m2 = 0, ms = 0, values = 0;
        for (std::size_t p = 0; p < size; ++p)
        {
          std::vector<double> v;
          for (std::size_t f = skip * size + p; f < frames; f += size)
            v.push_back(data[f * channels + c]);
          double mean = 0;
          for (double x : v)
            mean += x / static_cast<double>(v.size());
          for (double x : v)
            m2 += (x - mean) * (x - mean);
          ms += mean * mean;
          values += static_cast<double>(v.size());
        }
        double const inputNoise = m2 / (values - static_cast<double>(size));
        double const residual   = inputNoise / (values / static_cast<double>(size));
        double const signal     = ms / static_cast<double>(size) - residual;
        check(std::abs(est[c].inputNoise / inputNoise - 1) < 1e-9 && std::abs(est[c].residualNoise / residual - 1) < 1e-9 && std::abs(est[c].signal / signal - 1) < 1e-9,
              std::format("noise totals, {} frames, channel {}", frames, c));
      }
    }
  }

  // pause/resume take effect at block boundaries; paused blocks are not averaged
  void testPause(std::mt19937_64 &rng)
  {
    std::size_t const                           size = 20, channels = 2, n = size * channels;
    std::uniform_int_distribution<std::int64_t> dist(-1000, 1000);
    std::vector<std::vector<std::int64_t>>      blocks(7, std::vector<std::int64_t>(n));
    for (auto &b : blocks)
      std::ranges::generate(b, [&]
                            { return dist(rng); });

    tda::Averager avg({ .blockSize = size, .channels = channels, .inputBits = 16, .skipBlocks = 1 });
    auto const    add = [&](std::size_t b, std::size_t from, std::size_t to)
    { avg.add(std::span<std::int64_t const>(blocks[b]).subspan(from * channels, (to - from) * channels)); };

    add(0, 0, size);  // skipped
    add(1, 0, size);  // averaged
    add(2, 0, 7);
    avg.pause(true);  // mid-block: block 2 is still completed
    check(avg.pauseRequested() && !avg.paused(), "pause pending until the block boundary");
    add(2, 7, size);
    check(avg.paused() && avg.blocks() == 2, "paused at the block boundary");
    add(3, 0, size);  // discarded
    add(4, 0, 5);
    avg.pause(false);  // mid-block: the rest of block 4 is discarded too
    check(avg.paused(), "resume pending until the block boundary");
    add(4, 5, size);
    check(!avg.paused() && avg.pausedBlocks() == 2, "resumed at the block boundary");
    add(5, 0, size);  // averaged
    avg.pause(true);  // at a boundary: at once
    check(avg.paused(), "pause at a boundary applies at once");
    add(6, 0, size);  // discarded

    std::vector<std::int64_t> out(n), ref(n);
    avg.average(out, 16);
    for (std::size_t i = 0; i < n; ++i)
      ref[i] = roundEven(blocks[1][i] + blocks[2][i] + blocks[5][i], 3);
    check(avg.blocks() == 3 && avg.skipped() == 1 && avg.pausedBlocks() == 3 && out == ref, "average skips the paused blocks");
    check(avg.noise().size() == channels, "noise estimate while paused");

    avg.reset();
    check(!avg.paused() && !avg.pauseRequested() && avg.pausedBlocks() == 0, "reset clears the pause");
  }

  void testParseCount()
  {
    struct Case
    {
      std::string_view             text;
      std::optional<std::uint64_t> value;
    };
    Case const cases[] = {
      { "65536", 65536 },
      { "32ki", 32768 },
      { "32Ki", 32768 },
      { "64ki", 65536 },
      { "1Mi", 1048576 },
      { "1.5Mi", 1572864 },
      { "2Gi", 2147483648ull },
      { "48k", 48000 },
      { "48K", 48000 },
      { "1.2M", 1200000 },
      { "2.5k", 2500 },
      { "0.5ki", 512 },
      { "4G", 4000000000ull },
      { "18446744073709551615", 18446744073709551615ull },
      { "1.0001k", std::nullopt },  // 1000.1: not whole
      { "0.3ki", std::nullopt },    // 307.2
      { "18446744073709551616", std::nullopt },
      { "20000000000G", std::nullopt },  // > 2^64
      { "", std::nullopt },
      { "ki", std::nullopt },
      { ".", std::nullopt },
      { "32 ki", std::nullopt },
      { "32kb", std::nullopt },
      { "-5", std::nullopt },
      { "1..5k", std::nullopt },
      { "32m", std::nullopt },  // no milli
    };
    for (auto const &c : cases)
      check(tda::parseCount(c.text) == c.value, std::format("parseCount(\"{}\")", c.text));
  }

  void testBlockForFft()
  {
    check(tda::blockForFft(96, 32768) == 32832, "96 for FFT 32k: 342 periods");
    check(tda::blockForFft(96, 98304) == 98304, "96 for FFT 96k: exact");
    check(tda::blockForFft(48000, 32768) == 48000, "period longer than the FFT: one period");
    check(tda::blockForFft(1000, 0) == 1000, "FFT 0: one period");
    check(tda::blockForFft(1, 65536) == 65536, "period 1");
    check(tda::blockForFft(3, UINT64_MAX) == UINT64_MAX, "largest exact multiple");
    check(tda::blockForFft(2, UINT64_MAX) == std::nullopt, "overflow");
  }

  void testBlockForTone()
  {
    auto const is = [](std::string_view f, std::uint32_t rate, std::uint64_t frames, std::uint64_t cycles)
    {
      auto const b = tda::blockForTone(f, rate);
      check(b && b->frames == frames && b->cycles == cycles, std::format("blockForTone({}, {})", f, rate));
    };
    is("1000", 96000, 96, 1);
    is("1k", 96000, 96, 1);
    is("1000.00", 96000, 96, 1);
    is("1000.5", 96000, 64000, 667);        // 2001/2 Hz: 96000*2/2001 reduced by gcd 3
    is("1000.37", 96000, 9600000, 100037);  // coprime: 100 s
    is("997", 48000, 48000, 997);
    is("440", 44100, 2205, 22);
    is("2.93", 96000, 9600000, 293);
    check(!tda::blockForTone("0", 48000), "0 Hz");
    check(!tda::blockForTone("", 48000), "empty");
    check(!tda::blockForTone("1e3", 48000), "exponent");
    check(!tda::blockForTone("1000", 0), "rate 0");
  }

  void testChooseTone()
  {
    auto const choose = [](std::string_view f, std::uint32_t rate, std::string_view dev, std::uint64_t fft)
    { return tda::chooseTone(*tda::parseDecimal(f), rate, *tda::parseDeviation(dev), fft); };
    auto const is = [&](std::string_view f, std::uint32_t rate, std::string_view dev, std::uint64_t fft, std::string_view used,
                        std::uint64_t block)
    {
      auto const c = choose(f, rate, dev, fft);
      check(c && tda::decimalText(c->f) == used && c->block == block,
            std::format("chooseTone({}, {}, {}, {}): {} {}", f, rate, dev, fft, c ? tda::decimalText(c->f) : "-", c ? c->block : 0));
    };
    is("1000.20", 96000, "1", 32768, "1000.00", 32832);  // keeps 2 decimals
    is("1000.20", 96000, "1", 0, "1000.00", 96);
    is("1000.20", 96000, "0", 32768, "1000.20", 160000);  // no deviation: as given
    is("1000.20", 96000, "0.1Hz", 0, "1000.20", 160000);  // 1000.10 .. 1000.30: nothing shorter
    is("1000.20", 96000, "0.5Hz", 0, "1000.00", 96);
    is("1000.5", 96000, "0", 32768, "1000.5", 64000);
    is("997.5", 48000, "1", 16384, "1000.0", 16416);
    is("1.0002k", 96000, "0", 0, "1000.2", 160000);
    check(tda::decimalText({ 5, 3 }) == "0.005" && tda::decimalText({ 100020, 2 }) == "1000.20", "decimalText");
    check(!choose("1000", 96000, "50", 0) || choose("1000", 96000, "50", 0)->f.m < 48000 * 1, "below Nyquist");
    check(!choose("1000.000000", 96000, "10", 0), "too many candidates");
  }

  void testErrors()
  {
    check(throws([]
                 { tda::Averager({ .blockSize = 0 }); }),
          "block size 0");
    check(throws([]
                 { tda::Averager({ .blockSize = 1, .channels = 0 }); }),
          "0 channels");
    check(throws([]
                 { tda::Averager({ .blockSize = 1, .inputBits = 33 }); }),
          "33 bits");
    check(throws([]
                 { tda::Averager({ .blockSize = std::numeric_limits<std::size_t>::max() / 2 + 1, .channels = 2 }); }),
          "block * channels beyond size_t");

    tda::Averager             ints({ .blockSize = 2, .channels = 2, .inputBits = 16 });
    std::vector<std::int64_t> out(4);
    check(throws([&]
                 { ints.average(out, 16); }),
          "average without blocks");
    check(throws([&]
                 { ints.add(std::vector<double> { 0, 0 }); }),
          "float into integer averager");
    check(throws([&]
                 { ints.add(std::vector<std::int64_t> { 0, 0, 0 }); }),
          "partial frame");
    ints.add(std::vector<std::int64_t> { 1, 2, 3, 4 });
    check(ints.noise().empty(), "no noise estimate from one block");
    check(throws([&]
                 { ints.average(out, 0); }),
          "0 output bits");
    std::vector<double> wrong(5), part(3);
    check(throws([&]
                 { ints.average(wrong); }),
          "output larger than a block");
    check(throws([&]
                 { ints.average(part, 2); }),
          "output range beyond the block");
    check(!throws([&]
                  { ints.average(part, 1); }),
          "output range inside the block");

    tda::Averager floats({ .blockSize = 1 });
    floats.add(std::vector<double> { 0.5 });
    std::vector<std::int64_t> one(1);
    check(throws([&]
                 { floats.average(one, 16); }),
          "integer average of float input");
  }
}

int main()
{
  std::mt19937_64 rng(12345);
  testRounding();
  testFloatRounding(rng);
  testChunks(rng);
  testFloatInput();
  testNoise(rng);
  testNoiseTotals(rng);
  testPause(rng);
  testParseCount();
  testBlockForFft();
  testBlockForTone();
  testChooseTone();
  testErrors();
  if (failures == 0)
    std::printf("all tests passed\n");
  return failures ? 1 : 0;
}
