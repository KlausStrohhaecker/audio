// Checks the convolver against a naive O(n*m) reference, for single blocks and for whole
// streams in all three execution modes (single thread, block-parallel, recursion-parallel),
// mono and multichannel; exact integer convolution against an __int128 reference, requantization;
// and the audio file reader/writer for all encodings.

#include "audio_file.hpp"
#include "convolver.hpp"
#include "requantize.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <random>
#include <span>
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
      std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
  }

  std::vector<double> naive(std::span<double const> a, std::span<double const> b)
  {
    std::vector<double> r(a.size() + b.size() - 1, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
      for (std::size_t j = 0; j < b.size(); ++j)
        r[i + j] += a[i] * b[j];
    return r;
  }

  std::vector<double> randomValues(std::size_t n, std::mt19937_64 &rng)
  {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double>                    v(n);
    std::ranges::generate(v, [&]
                          { return dist(rng); });
    return v;
  }

  double maxError(std::span<double const> x, std::span<double const> y)
  {
    double e = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
      e = std::max(e, std::abs(x[i] - y[i]));
    return e;
  }

  std::vector<double> stream(std::span<double const> signal, std::span<double const> kernel, unsigned threads,
                             conv::StreamPlan *planOut = nullptr)
  {
    conv::StreamPlan const plan = conv::planStream(signal.size(), kernel.size(), threads);
    if (planOut)
      *planOut = plan;
    std::vector<double> out;
    std::size_t         pos = 0;
    conv::convolveStream(
        plan,
        [&](std::span<double> buf)
        {
          std::size_t const n = std::min(buf.size(), signal.size() - pos);
          std::copy_n(signal.begin() + pos, n, buf.begin());
          pos += n;
          return n;
        },
        kernel,
        [&](std::span<double const> buf)
        {
          out.insert(out.end(), buf.begin(), buf.end());
          return buf.size();
        });
    return out;
  }

  void testPartition()
  {
    for (std::size_t n = 1; n < 5000; ++n)
    {
      conv::Partition const p = conv::choosePartition(n);
      check(p.size() >= n && p.atom <= conv::kMaxAtom && (p.nesting == 0 || p.atom > conv::kMaxAtom / 2),
            "choosePartition(" + std::to_string(n) + ")");
    }
  }

  void testBlocks(std::mt19937_64 &rng)
  {
    for (std::size_t n : { 1u, 2u, 3u, 7u, 16u, 31u, 32u, 33u, 64u, 100u, 257u, 1000u, 3001u })
    {
      conv::Partition const p = conv::choosePartition(n);
      std::size_t const     L = p.size();
      auto const            a = randomValues(L, rng);
      auto const            b = randomValues(L, rng);
      std::vector<double>   r(2 * L), scratch(conv::blockScratchSize(p));
      conv::convolveBlock(p, a.data(), b.data(), r.data(), scratch.data());
      auto const ref = naive(a, b);
      check(maxError(std::span(r).first(ref.size()), ref) < 1e-10 * static_cast<double>(L) && r.back() == 0.0,
            "convolveBlock size " + std::to_string(L));
    }
  }

  void testStreams(std::mt19937_64 &rng)
  {
    struct Case
    {
      std::size_t signal, kernel;
    };
    for (auto const [ns, nk] : { Case { 1, 1 }, Case { 5, 1 }, Case { 3, 2 }, Case { 2, 2 }, Case { 100, 33 },
                                 Case { 1000, 37 }, Case { 5000, 300 }, Case { 20000, 100 }, Case { 3000, 2999 },
                                 Case { 4096, 2048 } })
    {
      auto const signal = randomValues(ns, rng);
      auto const kernel = randomValues(nk, rng);
      auto const ref    = naive(signal, kernel);

      std::vector<double> single;
      for (unsigned threads : { 1u, 4u, 12u })
      {
        conv::StreamPlan  plan;
        auto const        out  = stream(signal, kernel, threads, &plan);
        std::string const name = "stream " + std::to_string(ns) + " x " + std::to_string(nk) + ", " + std::to_string(threads)
            + " threads" + (plan.recursionDepth ? " (recursion-parallel)" : plan.threads > 1 ? " (block-parallel)"
                                                                                             : "");
        check(out.size() == ref.size() && maxError(out, ref) < 1e-10 * static_cast<double>(nk), name);
        if (threads == 1)
          single = out;
        else
          check(out == single, name + ": not bit-identical to single thread");
      }
    }
  }

  void testShortRead()
  {
    conv::StreamPlan const plan = conv::planStream(100, 10, 1);
    std::vector<double>    k(10, 1.0);
    bool                   threw = false;
    try
    {
      conv::convolveStream(
          plan, [](std::span<double> buf)
          { return buf.size() / 2; }, k,
          [](std::span<double const> buf)
          { return buf.size(); });
    }
    catch (std::runtime_error const &)
    {
      threw = true;
    }
    check(threw, "short read must throw");
  }
  // interleaved multichannel stream; reference: per output channel naive convolution
  void testMultichannel(std::mt19937_64 &rng)
  {
    struct Case
    {
      unsigned    sc, kc;
      std::size_t ns, nk;
    };
    for (auto const [sc, kc, ns, nk] : { Case { 2, 1, 5000, 300 }, Case { 1, 2, 5000, 300 }, Case { 2, 2, 5000, 300 },
                                         Case { 3, 3, 777, 64 }, Case { 2, 2, 3000, 2999 }, Case { 1, 4, 10, 3 } })
    {
      std::vector<std::vector<double>> sig(sc), ker(kc);
      for (auto &v : sig)
        v = randomValues(ns, rng);
      for (auto &v : ker)
        v = randomValues(nk, rng);
      std::vector<double> inter(ns * sc);
      for (std::size_t f = 0; f < ns; ++f)
        for (unsigned c = 0; c < sc; ++c)
          inter[f * sc + c] = sig[c][f];
      std::vector<std::span<double const>> kspans(ker.begin(), ker.end());

      for (unsigned threads : { 1u, 12u })
      {
        conv::StreamPlan const plan = conv::planStream(ns, nk, threads, sc, kc);
        unsigned const         C    = plan.outputChannels;
        std::vector<double>    out;
        std::size_t            pos = 0;
        conv::convolveStream(
            plan,
            [&](std::span<double> buf)
            {
              std::size_t const frames = std::min(buf.size() / sc, ns - pos);
              std::copy_n(inter.begin() + pos * sc, frames * sc, buf.begin());
              pos += frames;
              return frames;
            },
            kspans,
            [&](std::span<double const> buf)
            {
              out.insert(out.end(), buf.begin(), buf.end());
              return buf.size() / C;
            });

        bool ok = out.size() == plan.outputSize() * C;
        for (unsigned c = 0; ok && c < C; ++c)
        {
          auto const          ref = naive(sig[sc == 1 ? 0 : c], ker[kc == 1 ? 0 : c]);
          std::vector<double> got(ref.size());
          for (std::size_t f = 0; f < ref.size(); ++f)
            got[f] = out[f * C + c];
          ok = maxError(got, ref) < 1e-10 * static_cast<double>(nk);
        }
        check(ok, "multichannel " + std::to_string(sc) + "ch x " + std::to_string(kc) + "ch, " + std::to_string(ns) + " x " + std::to_string(nk) + ", " + std::to_string(threads) + " threads");
      }
    }
    bool threw = false;
    try
    {
      conv::planStream(100, 10, 1, 2, 3);
    }
    catch (std::invalid_argument const &)
    {
      threw = true;
    }
    check(threw, "2 x 3 channels must be rejected");
  }

  void testEncodings()
  {
    using audio::Encoding;
    for (Encoding e : { Encoding::U8, Encoding::S8, Encoding::U16, Encoding::S16, Encoding::U24, Encoding::S24,
                        Encoding::U32, Encoding::S32, Encoding::F32, Encoding::F64 })
    {
      std::size_t const      bits = 8 * audio::bytesPerSample(e);
      double const           lsb  = audio::isFloat(e) ? 0.0 : std::ldexp(1.0, 1 - static_cast<int>(bits));
      std::vector<double>    in { 0.0, 0.5, -0.5, -1.0, 0.25 + lsb, 1.0 - lsb, 0.123456789, 2.0, -3.0 };
      std::vector<std::byte> bytes(in.size() * audio::bytesPerSample(e));
      double                 peak    = 0;
      std::uint64_t const    clipped = audio::encode(e, in.data(), bytes.data(), in.size(), 1.0, peak);
      std::vector<double>    out(in.size());
      audio::decode(e, bytes.data(), out.data(), out.size());

      std::string const n = "encoding " + std::string(audio::name(e));
      check(peak == 3.0, n + ": peak");
      check(clipped == (audio::isFloat(e) ? 0u : 2u), n + ": clip count");
      double const tol = audio::isFloat(e) ? (e == Encoding::F32 ? 1e-7 : 0.0) : lsb / 2;
      for (std::size_t i = 0; i < 7; ++i)
        check(std::abs(out[i] - in[i]) <= tol, n + ": value " + std::to_string(in[i]));
      if (!audio::isFloat(e))
        check(out[7] == 1.0 - lsb && out[8] == -1.0, n + ": clipping");
      check(audio::parseEncoding(audio::name(e)) == e, n + ": name round trip");
    }
    check(audio::parseEncoding("s2") == Encoding::S16 && audio::parseEncoding("dbl") == Encoding::F64
              && audio::parseEncoding("ub") == Encoding::U8 && audio::parseEncoding("sl") == Encoding::S32
              && !audio::parseEncoding("ul"),
          "encoding aliases");
  }

  void testFiles(std::mt19937_64 &rng)
  {
    using audio::Container;
    using audio::Encoding;
    auto const dir = std::filesystem::temp_directory_path() / ("convolver_test_" + std::to_string(rng()));
    std::filesystem::create_directories(dir);

    struct Case
    {
      Container   container;
      Encoding    encoding;
      unsigned    channels;
      std::size_t frames;
    };
    for (auto const [container, encoding, channels, frames] :
         { Case { Container::Wav, Encoding::U8, 1, 101 }, Case { Container::Wav, Encoding::S16, 2, 100 },
           Case { Container::Wav, Encoding::S24, 2, 77 }, Case { Container::Wav, Encoding::S24, 1, 77 },
           Case { Container::Wav, Encoding::S32, 6, 10 }, Case { Container::Wav, Encoding::F32, 2, 1000 },
           Case { Container::Wav, Encoding::F64, 1, 5 }, Case { Container::Raw, Encoding::S16, 1, 33 },
           Case { Container::Raw, Encoding::U24, 1, 33 }, Case { Container::Raw, Encoding::F64, 1, 33 } })
    {
      std::string const name = std::string(container == Container::Wav ? "wav " : "raw ") + std::string(audio::name(encoding))
          + " " + std::to_string(channels) + "ch";
      auto const path = dir / ("t." + std::string(container == Container::Wav ? "wav" : audio::name(encoding)));
      auto       data = randomValues(frames * channels, rng);
      {
        audio::Writer w(path, { container, encoding }, channels, 44100, frames);
        w.write(std::span(data).first(data.size() / 2 / channels * channels));
        w.write(std::span(data).subspan(data.size() / 2 / channels * channels));
        w.close();
      }
      audio::Reader r(path);  // type detected from header / extension
      auto const   &f = r.format();
      check(f.type.container == container && f.type.encoding == encoding && f.channels == channels && f.frames == frames
                && (container == Container::Raw || f.sampleRate == 44100),
            name + ": format");
      auto const   ch  = r.readChannels();
      double const tol = audio::isFloat(encoding) ? (encoding == Encoding::F32 ? 1e-7 : 0.0)
                                                  : std::ldexp(1.0, -8 * static_cast<int>(audio::bytesPerSample(encoding)) + 1);
      bool         ok  = ch.size() == channels;
      for (unsigned c = 0; ok && c < channels; ++c)
        for (std::size_t i = 0; i < frames; ++i)
          ok = ok && std::abs(ch[c][i] - data[i * channels + c]) <= tol;
      check(ok, name + ": samples");
    }

    // a WAV with an unknown extension is still detected; a raw file without known extension is f8
    std::filesystem::copy_file(dir / "t.wav", dir / "wav.bin");
    check(audio::Reader(dir / "wav.bin").format().type.container == Container::Wav, "WAV detection by header");
    check(audio::Reader(dir / "t.f64", audio::FileType { Container::Raw, Encoding::S32 }).format().frames == 66, "forced type");
    std::filesystem::copy_file(dir / "t.f64", dir / "f8.bin");
    check(audio::Reader(dir / "f8.bin").format().type.encoding == Encoding::F64, "default type f8");

    std::filesystem::remove_all(dir);
  }
  void testRequantize()
  {
    using conv::Rounding;
    struct Case
    {
      std::int64_t x;
      int          shift;
      std::int64_t even, up, floor;
    };
    for (auto const [x, shift, even, up, floor] :
         { Case { 3, 1, 2, 2, 1 }, Case { 1, 1, 0, 1, 0 }, Case { -1, 1, 0, 0, -1 }, Case { -3, 1, -2, -1, -2 },
           Case { 5, 2, 1, 1, 1 }, Case { 7, 2, 2, 2, 1 }, Case { -7, 2, -2, -2, -2 }, Case { -6, 2, -2, -1, -2 },
           Case { 10, 2, 2, 3, 2 }, Case { 42, 0, 42, 42, 42 }, Case { -42, 0, -42, -42, -42 }, Case { -5, -3, -40, -40, -40 } })
    {
      std::string const n = "requantize(" + std::to_string(x) + ", " + std::to_string(shift) + ")";
      check(conv::requantize(x, shift, Rounding::Even) == even, n + " even");
      check(conv::requantize(x, shift, Rounding::Up) == up, n + " up");
      check(conv::requantize(x, shift, Rounding::Floor) == floor, n + " floor");
    }
    constexpr auto max64 = std::numeric_limits<std::int64_t>::max();
    constexpr auto min64 = std::numeric_limits<std::int64_t>::min();
    check(conv::requantize(conv::i128 { 1 } << 62, -2, Rounding::Even) == max64, "left shift saturates up");
    check(conv::requantize(-(conv::i128 { 1 } << 62), -1, Rounding::Even) == min64, "left shift exact at int64 min");
    check(conv::requantize(conv::i128 { 1 } << 100, 10, Rounding::Even) == max64, "result saturates");
    check(conv::requantize((conv::i128 { 1 } << 100) + (conv::i128 { 1 } << 50), 50, Rounding::Floor)
              == (std::int64_t { 1 } << 50) + 1,
          "128-bit right shift");
    check(conv::toSigned(std::uint64_t(0) - 5) == -5 && conv::toSigned(conv::u128(0) - 5) == -5, "two's complement");
    // s16 output: 32767.5 rounds up (even: 32768 clips), 32767.4 does not
    check(conv::minimalShift(-65535, 65534, 16, Rounding::Even) == 1 && conv::minimalShift(-65536, 65535, 16, Rounding::Even) == 2
              && conv::minimalShift(-65536, 65535, 16, Rounding::Floor) == 1 && conv::minimalShift(-3, 3, 16, Rounding::Even) == -13,
          "minimalShift");
  }

  // exact integer streams; reference: naive convolution in __int128
  template <conv::Sample T>
  void testExact(std::mt19937_64 &rng, unsigned bits, std::string const &tname)
  {
    struct Case
    {
      unsigned    sc, kc;
      std::size_t ns, nk;
    };
    std::uniform_int_distribution<std::int64_t> dist(-(std::int64_t { 1 } << (bits - 1)), (std::int64_t { 1 } << (bits - 1)) - 1);
    for (auto const [sc, kc, ns, nk] : { Case { 1, 1, 5000, 300 }, Case { 2, 1, 3000, 1000 }, Case { 2, 2, 4096, 4096 },
                                         Case { 1, 2, 20000, 100 }, Case { 1, 1, 7, 1 } })
    {
      std::vector<std::vector<std::int64_t>> sig(sc, std::vector<std::int64_t>(ns)), ker(kc, std::vector<std::int64_t>(nk));
      for (auto &v : sig)
        std::ranges::generate(v, [&]
                              { return dist(rng); });
      for (auto &v : ker)
        std::ranges::generate(v, [&]
                              { return dist(rng); });
      sig[0][0] = ker[0][0] = -(std::int64_t { 1 } << (bits - 1));  // extreme values
      std::vector<std::vector<T>> kerT;
      for (auto const &k : ker)
      {
        auto &kt = kerT.emplace_back(nk);
        std::ranges::transform(k, kt.begin(), [](std::int64_t v)
                               { return static_cast<T>(v); });
      }
      std::vector<std::span<T const>> kspans(kerT.begin(), kerT.end());

      for (unsigned threads : { 1u, 12u })
      {
        conv::StreamPlan const plan = conv::planStream<T>(ns, nk, threads, sc, kc);
        unsigned const         C    = plan.outputChannels;
        std::vector<T>         out;
        std::size_t            pos = 0;
        conv::convolveStream<T>(
            plan,
            [&](std::span<T> buf)
            {
              std::size_t const frames = std::min(buf.size() / sc, ns - pos);
              for (std::size_t f = 0; f < frames; ++f)
                for (unsigned c = 0; c < sc; ++c)
                  buf[f * sc + c] = static_cast<T>(sig[c][pos + f]);
              pos += frames;
              return frames;
            },
            kspans,
            [&](std::span<T const> buf)
            {
              out.insert(out.end(), buf.begin(), buf.end());
              return buf.size() / C;
            });

        bool ok = out.size() == plan.outputSize() * C;
        for (unsigned c = 0; ok && c < C; ++c)
        {
          auto const &a = sig[sc == 1 ? 0 : c];
          auto const &b = ker[kc == 1 ? 0 : c];
          for (std::size_t n = 0; ok && n < plan.outputSize(); ++n)
          {
            conv::i128 ref = 0;
            for (std::size_t j = n >= ns ? n - ns + 1 : 0; j <= std::min(n, nk - 1); ++j)
              ref += conv::i128 { a[n - j] } * b[j];
            ok = conv::toSigned(out[n * C + c]) == ref;
          }
        }
        check(ok, "exact " + tname + " " + std::to_string(bits) + "-bit values, " + std::to_string(sc) + "ch x " + std::to_string(kc) + "ch, " + std::to_string(ns) + " x " + std::to_string(nk) + ", " + std::to_string(threads) + " threads");
      }
    }
  }

  void testIntegerFiles(std::mt19937_64 &rng)
  {
    using audio::Container;
    using audio::Encoding;
    auto const dir = std::filesystem::temp_directory_path() / ("convolver_int_test_" + std::to_string(rng()));
    std::filesystem::create_directories(dir);
    for (auto const &[container, encoding] :
         { std::pair { Container::Wav, Encoding::U8 }, std::pair { Container::Wav, Encoding::S16 }, std::pair { Container::Wav, Encoding::S24 },
           std::pair { Container::Wav, Encoding::S32 }, std::pair { Container::Raw, Encoding::S8 }, std::pair { Container::Raw, Encoding::U16 },
           std::pair { Container::Raw, Encoding::U24 }, std::pair { Container::Raw, Encoding::U32 } })
    {
      std::int64_t const        half = std::int64_t { 1 } << (audio::bitsPerSample(encoding) - 1);
      std::vector<std::int64_t> in { -half, half - 1, 0, 1, -1, half / 3, -half / 7, half, -half - 5, 3 };  // 2 clip, 10 values
      auto const                path = dir / ("i." + std::string(container == Container::Wav ? "wav" : audio::name(encoding)));
      std::uint64_t             clipped, peak;
      {
        audio::Writer w(path, { container, encoding }, 2, 48000, in.size() / 2);
        w.writeInt(in);
        w.close();
        clipped = w.clipped();
        peak    = w.peakInt();
      }
      audio::Reader r(path);
      auto const    ch = r.readChannelsInt();
      std::string   n  = std::string(container == Container::Wav ? "wav " : "raw ") + std::string(audio::name(encoding));
      bool          ok = ch.size() == (container == Container::Wav ? 2u : 1u);
      if (ok && container == Container::Wav)
        for (std::size_t i = 0; i < in.size(); ++i)
        {
          std::int64_t const expect = std::clamp(in[i], -half, half - 1);
          ok                        = ok && ch[i % 2][i / 2] == expect;
        }
      else if (ok)
        for (std::size_t i = 0; i < in.size(); ++i)
          ok = ok && ch[0][i] == std::clamp(in[i], -half, half - 1);
      check(ok, n + ": integer round trip");
      check(clipped == 2 && peak == static_cast<std::uint64_t>(half + 5), n + ": clip count and peak");
    }
    std::filesystem::remove_all(dir);
  }
}

int main()
{
  std::mt19937_64 rng(12345);
  testPartition();
  testBlocks(rng);
  testStreams(rng);
  testShortRead();
  testMultichannel(rng);
  testEncodings();
  testFiles(rng);
  testRequantize();
  testExact<std::uint64_t>(rng, 16, "u64");
  testExact<std::uint64_t>(rng, 24, "u64");
  testExact<conv::u128>(rng, 32, "u128");
  testIntegerFiles(rng);
  if (failures == 0)
    std::puts("all convolver tests passed");
  return failures == 0 ? 0 : 1;
}
