// tda -- command line front end of the time-domain averager (tda.hpp): file types, options, reporting.

#include "audio_file.hpp"
#include "report.hpp"
#include "tda.hpp"
#include "units.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <new>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
  constexpr std::string_view kVersion = " -- tda (time-domain averaging) V1.0 -- \n";

  constexpr std::string_view kUsage
      = " Usage: tda  [options]  -b <frames>  [-t type] <input>  [-t type] <output>\n"
        "  Splits the input into consecutive blocks of <frames> frames and writes the sample-wise\n"
        "  average of all complete blocks (after the skipped ones) as one block to the output.\n"
        "  A trailing partial block is ignored. Channels are averaged independently.\n"
        "\n"
        " File types: -t <type> before a file name, else WAV header detection, else file extension, else f8:\n"
        "  wav                                 WAV/RF64: PCM u8 s16 s24 s32, float f32 f64, any channel count\n"
        "  s1 s8 sb | s2 s16 sw | s3 s24 | s4 s32 sl    headerless signed integer, 8/16/24/32 bit\n"
        "  u1 u8 ub | u2 u16 uw | u3 u24 | u4 u32       headerless unsigned integer, 8/16/24/32 bit\n"
        "  f4 f32 | f8 f64 dbl                          headerless float, 32/64 bit\n"
        "  Headerless files are little-endian and mono (multichannel output is written interleaved).\n"
        "\n"
        " Options:\n"
        "  -b <n>     block size in frames, > 0 (required). Multipliers: ki Mi Gi (2^10 2^20 2^30)\n"
        "             and k M G (10^3 10^6 10^9), e.g. 64ki = 65536, 48k = 48000, 1.5Mi = 1572864.\n"
        "             Suffix Hz: the shortest block in which a tone of that frequency repeats\n"
        "             exactly at the sample rate, e.g. 1000.37Hz (or 1kHz); combine with -f\n"
        "  -d <band>  with -b <f>Hz: the band for the hint naming a nearby tone with a shorter\n"
        "             block, for the next recording: a percentage (default 1; e.g. 0.5, 2%)\n"
        "             or a frequency (e.g. 0.5Hz); 0 turns the hint off. The average always\n"
        "             uses <f> itself\n"
        "  -f <n>     FFT size: -b gives the signal period, and the block becomes the smallest whole\n"
        "             number of periods covering an FFT of <n> (best for spectrum analysis),\n"
        "             e.g. -b 96 -f 32ki gives 32832\n"
        "  -k <n>     number of initial blocks to skip (default 0)\n"
        "  -q         quiet operation\n"
        "  -e <enc>   sample encoding of WAV output: u8 s16 s24 s32 f32 f64\n"
        "             (default: the input's integer encoding for integer inputs, else f32)\n"
        "  -r <Hz>    sample rate written to WAV output (default: from a WAV input, else 48000)\n"
        "\n"
        " Integer inputs are summed exactly; the average is rounded once (to nearest, ties to even)\n"
        " to the output encoding, also for float outputs. Float inputs use compensated summation.\n";

  struct Error : std::runtime_error
  {
    using std::runtime_error::runtime_error;
  };

  struct UsageError : Error
  {
    using Error::Error;
  };

  template <class... Args>
  void print(std::FILE *f, std::format_string<Args...> fmt, Args &&...args)
  {
    std::string const s = std::format(fmt, std::forward<Args>(args)...);
    std::fwrite(s.data(), 1, s.size(), f);
  }

  struct FileArg
  {
    std::filesystem::path          path;
    std::optional<audio::FileType> type;  // from -t
  };

  struct Options
  {
    bool                           verbose   = true;
    std::uint64_t                  blockSize = 0;
    std::uint64_t                  skip      = 0;
    std::uint64_t                  fftSize   = 0;                 // > 0: -b is the period, rounded up to cover this FFT
    std::uint64_t                  period    = 0;                 // -b as given
    std::string                    tone;                          // -b <f>Hz: the frequency (without "Hz"), resolved at the sample rate
    std::string                    blockInfo;                     // how the block size was derived, for the report
    std::string                    toneInfo;                      // -b <f>Hz: the tone line of the report
    tda::Deviation                 hintBand { { 1, 0 }, false };  // -d: the band for the tone hint (default 1 %)
    bool                           hintBandSet = false;
    std::uint32_t                  sampleRate  = 0;  // 0: from input
    std::optional<audio::Encoding> wavEncoding;
    FileArg                        input, output;
  };

  template <class T>
  T parseNumber(std::string_view s, std::string_view what)
  {
    T v {};
    auto const [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc {} || end != s.data() + s.size())
      throw UsageError(std::format("Invalid {} '{}'", what, s));
    return v;
  }

  Options parseArgs(std::span<char *const> args)
  {
    Options                        opt;
    std::size_t                    nFiles = 0;
    std::optional<audio::FileType> pendingType;
    for (std::size_t i = 1; i < args.size(); ++i)
    {
      std::string_view const arg     = args[i];
      auto const             valueOf = [&]() -> std::string_view
      {
        if (i + 1 >= args.size())
          throw UsageError(std::format("Option '{}' needs a value", arg));
        return args[++i];
      };

      if (arg.size() < 2 || arg[0] != '-')
      {
        if (nFiles == 2)
          throw UsageError("Too many file names");
        (nFiles++ ? opt.output : opt.input) = FileArg { std::filesystem::path(arg), std::exchange(pendingType, std::nullopt) };
      }
      else if (arg == "-q")
        opt.verbose = false;
      else if (arg == "-b")
      {
        std::string_view v = valueOf();
        if (v.ends_with("Hz"))
        {
          v.remove_suffix(2);
          if (!tda::blockForTone(v, 48000))
            throw UsageError(std::format("Invalid frequency '{}Hz' (e.g. 1000Hz, 1000.37Hz, 1.5kHz)", v));
          opt.tone      = v;
          opt.blockSize = 1;  // resolved in run()
          continue;
        }
        opt.tone.clear();
        auto const b = tda::parseCount(v);
        if (!b)
          throw UsageError(std::format("Invalid block size '{}' (a whole number of frames, e.g. 65536, 64ki, 48k)", v));
        opt.blockSize = *b;
        if (opt.blockSize == 0)
          throw UsageError("Block size must be > 0");
        if (opt.blockSize > std::numeric_limits<std::size_t>::max())
          throw UsageError(std::format("Block size {} is too large for this system", opt.blockSize));
      }
      else if (arg == "-d")
      {
        std::string_view const v = valueOf();
        auto const             d = tda::parseDeviation(v);
        if (!d)
          throw UsageError(std::format("Invalid band '{}' (a percentage, e.g. 1 or 0.5%, or a frequency, e.g. 0.5Hz)", v));
        opt.hintBand    = *d;
        opt.hintBandSet = true;
      }
      else if (arg == "-f")
      {
        std::string_view const v = valueOf();
        auto const             f = tda::parseCount(v);
        if (!f || *f == 0)
          throw UsageError(std::format("Invalid FFT size '{}'", v));
        opt.fftSize = *f;
      }
      else if (arg == "-k")
        opt.skip = parseNumber<std::uint64_t>(valueOf(), "number of skipped blocks");
      else if (arg == "-t")
      {
        std::string_view const t = valueOf();
        pendingType              = audio::parseFileType(t);
        if (!pendingType)
          throw UsageError(std::format("Unknown file type '{}'", t));
      }
      else if (arg == "-e")
      {
        std::string_view const e = valueOf();
        opt.wavEncoding          = audio::parseEncoding(e);
        if (!opt.wavEncoding)
          throw UsageError(std::format("Unknown sample encoding '{}'", e));
      }
      else if (arg == "-r")
      {
        opt.sampleRate = parseNumber<std::uint32_t>(valueOf(), "sample rate");
        if (opt.sampleRate == 0)
          throw UsageError("Invalid sample rate '0'");
      }
      else
        throw UsageError(std::format("Unknown option '{}'", arg));
    }
    if (pendingType)
      throw UsageError("-t must be followed by a file name");
    if (nFiles != 2)
      throw UsageError("Wrong number of arguments!");
    if (opt.blockSize == 0)
      throw UsageError("The block size (-b) is required");
    if (opt.hintBandSet && opt.tone.empty())
      throw UsageError("-d needs the block size as a frequency, e.g. -b 1000.20Hz -d 0.5");
    return opt;
  }

  // the WAV encoding with the same number of bits
  audio::Encoding wavIntegerEncoding(audio::Encoding e)
  {
    switch (audio::bitsPerSample(e))
    {
      case 8:
        return audio::Encoding::U8;
      case 16:
        return audio::Encoding::S16;
      case 24:
        return audio::Encoding::S24;
      default:
        return audio::Encoding::S32;
    }
  }

  // output type: -t, else file extension, else f8; WAV encoding from -e, else the input's integer
  // encoding (integer input) or f32 (float input)
  audio::FileType outputType(Options const &opt, audio::Encoding inputEncoding)
  {
    std::string const ext = opt.output.path.extension().string();
    std::string_view  e   = ext;
    e.remove_prefix(e.empty() ? 0 : 1);
    audio::FileType type = opt.output.type.value_or(audio::parseFileType(e).value_or(audio::FileType {}));
    if (type.container == audio::Container::Wav)
      type.encoding = opt.wavEncoding.value_or(audio::isFloat(inputEncoding) ? audio::Encoding::F32 : wavIntegerEncoding(inputEncoding));
    else if (opt.wavEncoding)
      throw UsageError(std::format("-e only applies to WAV output; '{}' is a headerless {} file", opt.output.path.string(),
                                   audio::name(type.encoding)));
    return type;
  }

  void printNoise(tda::Averager const &avg)
  {
    print(stdout, "{}", tda::report::averages(avg.blocks(), " "));
    auto const estimates = avg.noise();
    if (estimates.empty())
    {
      print(stdout, " (noise estimate needs at least 2 blocks)\n");
      return;
    }
    print(stdout, "{}", tda::report::noiseTable(estimates, " "));
    print(stdout, " (assumes noise uncorrelated between blocks and a signal exactly periodic with the block size)\n");
  }

  // streams the input through the averager in chunks
  template <class T, class Read>
  void feed(tda::Averager &avg, Read &&read, unsigned channels, std::uint64_t frames)  // frames: complete blocks only
  {
    constexpr std::size_t kChunkFrames = 65536;
    std::vector<T>        buf(kChunkFrames * channels);
    while (frames)
    {
      std::size_t const want = static_cast<std::size_t>(std::min<std::uint64_t>(frames, kChunkFrames));
      std::size_t const got  = read(std::span<T>(buf.data(), want * channels));
      if (got == 0)
        throw Error("unexpected end of input file");
      avg.add(std::span<T const>(buf.data(), got * channels));
      frames -= got;
    }
  }

  // writes the average, rounded once from the exact sums for integer input
  void writeAverage(tda::Averager const &avg, audio::Writer &out, audio::Encoding enc)
  {
    std::size_t const n = avg.config().blockSize * avg.config().channels;
    if (avg.exact() && !audio::isFloat(enc))
    {
      std::vector<std::int64_t> v(n);
      avg.average(v, audio::bitsPerSample(enc));
      out.writeInt(v);
    }
    else if (enc == audio::Encoding::F32)
    {
      // values already rounded to float precision, so the writer's double -> float conversion is exact
      std::vector<float> f(n);
      avg.average(f);
      out.write(std::vector<double>(f.begin(), f.end()));
    }
    else
    {
      std::vector<double> v(n);
      avg.average(v);
      out.write(v);
    }
  }

  // the block size from -b (frames or a tone frequency) and -f, at the sample rate
  void resolveBlock(Options &opt, std::uint32_t rate)
  {
    opt.period = opt.blockSize;
    if (!opt.tone.empty())
    {
      auto const t = tda::blockForTone(opt.tone, rate);
      if (!t)
        throw Error(std::format("A tone of {} Hz needs too long a block at {} Hz", opt.tone, rate));
      opt.period    = t->frames;
      opt.blockInfo = std::format(" block size from -b: {} Hz at {} Hz repeats exactly every {} frames ({} cycle(s))\n", opt.tone, rate,
                                  t->frames, t->cycles);
    }
    opt.blockSize = opt.period;
    if (opt.fftSize)
    {
      auto const block = tda::blockForFft(opt.period, opt.fftSize);
      if (!block)
        throw Error("Block size too large");
      opt.blockSize = *block;
      opt.blockInfo += std::format(" block size from -f: {} period(s) of {} frames{}, covering the FFT of {}\n", opt.blockSize / opt.period,
                                   opt.period, tda::periodText(opt.period, rate), opt.fftSize);
    }
    if (opt.blockSize > std::numeric_limits<std::size_t>::max())
      throw Error(std::format("Block size {} is too large for this system", opt.blockSize));
    if (!opt.tone.empty())  // as in tda-ctrl status
    {
      auto const          given = *tda::parseDecimal(opt.tone);
      auto const          t     = *tda::blockForTone(given, rate);
      std::uint64_t const n     = opt.blockSize / t.frames;
      opt.toneInfo              = std::format(" tone: {} Hz: {} cycle(s) per block{}\n", tda::decimalText(given), n * t.cycles,
                                 n == 1 ? std::string() : std::format(" ({} x {} cycle(s) in {} frames)", n, t.cycles, t.frames));
      // the recording holds this tone, so it is used as it is; for the next recording, name the tone
      // tda-ctrl set-blocksize would pick (within the -d band, default +-1 %, same decimals)
      if (auto const c = tda::chooseTone(given, rate, opt.hintBand, opt.fftSize); c && c->f.m != given.m && c->block < opt.blockSize)
        opt.toneInfo += std::format(" hint: for the next recording, {} Hz ({:+.3g} %, best with dev {}{}) would need a block of only {} frames: -b {}Hz{}\n",
                                    tda::decimalText(c->f),
                                    (static_cast<double>(c->f.m) - static_cast<double>(given.m)) / static_cast<double>(given.m) * 100,
                                    tda::decimalText(opt.hintBand.value), opt.hintBand.hz ? " Hz" : " %", c->block, tda::decimalText(c->f),
                                    opt.fftSize ? std::format(" -f {}", opt.fftSize) : std::string());
    }
  }

  void run(Options opt)
  {
    auto const          start = std::chrono::steady_clock::now();
    audio::Reader       in(opt.input.path, opt.input.type);
    auto const         &f    = in.format();
    std::uint32_t const rate = opt.sampleRate ? opt.sampleRate : f.sampleRate ? f.sampleRate
                                                                              : 48000;
    resolveBlock(opt, rate);

    std::error_code ec;
    if (std::filesystem::equivalent(opt.input.path, opt.output.path, ec))
      throw Error(std::format("Output file '{}' is also the input file", opt.output.path.string()));

    std::uint64_t const available = f.frames / opt.blockSize;
    if (available <= opt.skip)
      throw Error(std::format("The input has {} frames = {} complete block(s) of {} frames; nothing left after skipping {}", f.frames,
                              available, opt.blockSize, opt.skip));
    std::uint64_t const blocks = available - opt.skip;

    audio::FileType const outType = outputType(opt, f.type.encoding);
    bool const            exact   = !audio::isFloat(f.type.encoding);

    if (opt.verbose)
    {
      print(stdout, " input:  {}: {}\n", opt.input.path.string(), f.describe());
      print(stdout, " output: {}: {}\n", opt.output.path.string(),
            audio::Format { outType, f.channels, outType.container == audio::Container::Wav ? rate : 0, opt.blockSize }.describe());
      print(stdout, "{}", opt.blockInfo);
      print(stdout, " block size {} frames{}, {} block(s) skipped, {} averaged, {} trailing frame(s) ignored\n", opt.blockSize,
            tda::periodText(opt.blockSize, rate), opt.skip, blocks, f.frames - available * opt.blockSize);
      print(stdout, "{}", opt.toneInfo);
      print(stdout, " {}\n", exact ? "exact integer summation, single rounding to the output encoding" : "float input: compensated summation");
    }

    std::unique_ptr<tda::Averager> avgPtr;
    try
    {
      avgPtr = std::make_unique<tda::Averager>(tda::Config { .blockSize  = static_cast<std::size_t>(opt.blockSize),
                                                             .channels   = f.channels,
                                                             .inputBits  = exact ? audio::bitsPerSample(f.type.encoding) : 0,
                                                             .skipBlocks = opt.skip });
    }
    catch (std::bad_alloc const &)
    {
      throw Error(std::format("Not enough memory for a block of {} frames x {} channels", opt.blockSize, f.channels));
    }
    tda::Averager &avg    = *avgPtr;
    std::uint64_t  frames = available * opt.blockSize;  // skipped and averaged blocks; the trailing partial block is not read
    if (exact)
      feed<std::int64_t>(avg, [&](std::span<std::int64_t> s)
                         { return in.readInt(s); }, f.channels, frames);
    else
      feed<double>(avg, [&](std::span<double> s)
                   { return in.read(s); }, f.channels, frames);
    if (avg.blocks() != blocks)
      throw Error("unexpected end of input file");

    audio::Writer out(opt.output.path, outType, f.channels, rate, opt.blockSize);
    writeAverage(avg, out, outType.encoding);
    out.close();

    if (opt.verbose)
    {
      printNoise(avg);
      std::chrono::duration<double> const elapsed = std::chrono::steady_clock::now() - start;
      if (!exact || audio::isFloat(outType.encoding))
        print(stdout, " output peak: {:.2f} dBFS\n", 20 * std::log10(out.peak()));
      else
        print(stdout, " output peak: {} LSB\n", out.peakInt());
      print(stdout, " done in {:.2f}sec\n", elapsed.count());
    }
    if (out.clipped())
      print(stderr, " Warning: {} samples clipped to the output range\n", out.clipped());
  }
}

int main(int argc, char *argv[])
{
  bool bannerShown = false;
  auto reportError = [&](char const *message)
  {
    std::fflush(stdout);
    if (!bannerShown)
      print(stderr, "{}", kVersion);
    print(stderr, " {}\n", message);
  };

  try
  {
    Options const opt = parseArgs(std::span(argv, static_cast<std::size_t>(argc)));
    if (opt.verbose)
    {
      print(stdout, "{}", kVersion);
      bannerShown = true;
    }
    run(opt);
    return 0;
  }
  catch (UsageError const &e)
  {
    reportError(e.what());
    print(stderr, "{}", kUsage);
  }
  catch (std::exception const &e)
  {
    reportError(e.what());
  }
  return 3;
}
