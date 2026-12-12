#include "audio_file.hpp"
#include "convolver.hpp"
#include "requantize.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
  constexpr std::string_view kVersion = " -- convolve V2.2 -- \n";

  constexpr std::string_view kUsage
      = " Usage: convolve  [options]  [-t type] <input-1>  [-t type] <input-2>  [-t type] <output>\n"
        "  Convolves input-1 with input-2. The longer input is streamed, the shorter one is held in memory.\n"
        "  With N channels on both inputs channel i is convolved with channel i;\n"
        "  a mono input is applied to every channel of the other input.\n"
        "\n"
        " File types: -t <type> before a file name, else WAV header detection, else file extension, else f8:\n"
        "  wav                                 WAV/RF64: PCM u8 s16 s24 s32, float f32 f64, any channel count\n"
        "  s1 s8 sb | s2 s16 sw | s3 s24 | s4 s32 sl    headerless signed integer, 8/16/24/32 bit\n"
        "  u1 u8 ub | u2 u16 uw | u3 u24 | u4 u32       headerless unsigned integer, 8/16/24/32 bit\n"
        "  f4 f32 | f8 f64 dbl                          headerless float, 32/64 bit\n"
        "  Headerless files are little-endian and mono (multichannel output is written interleaved).\n"
        "\n"
        " Options:\n"
        "  -q         quiet operation\n"
        "  -j <n>     number of worker threads (default: all hardware threads)\n"
        "  -e <enc>   sample encoding of WAV output: u8 s16 s24 s32 f32 f64 (default f32)\n"
        "  -g <dB>    gain applied to the output (default 0)\n"
        "  -r <Hz>    sample rate written to WAV output (default: from WAV inputs, else 48000)\n"
        "\n"
        " Exact integer mode (integer inputs and output only):\n"
        "  -x         compute the convolution exactly in 64- or 128-bit integer arithmetic; the only\n"
        "             loss is one final right shift with rounding to the output word size\n"
        "  -s <n>     right shift in bits (negative: left shift). Default: unity, the same level as\n"
        "             float mode, i.e. (signal bits-1) + (kernel bits-1) - (output bits-1)\n"
        "  -R <mode>  rounding of the shifted-out bits: even (default, ties to even), up (ties up),\n"
        "             floor (plain arithmetic shift)\n"
        "  WAV output defaults to the signal's integer encoding; -g is not available.\n";

  struct Error : std::runtime_error
  {
    using std::runtime_error::runtime_error;
  };

  struct UsageError : Error
  {
    using Error::Error;
  };

  bool progressLineOpen = false;  // a progress line without line feed is on stdout

  template <class... Args>
  void print(std::FILE *f, std::format_string<Args...> fmt, Args &&...args)
  {
    std::string const s = std::format(fmt, std::forward<Args>(args)...);
    std::fwrite(s.data(), 1, s.size(), f);
  }

  std::string toString(conv::i128 v)
  {
    conv::u128  u = v < 0 ? conv::u128 { 0 } - static_cast<conv::u128>(v) : static_cast<conv::u128>(v);
    std::string s;
    do
    {
      s.insert(s.begin(), static_cast<char>('0' + static_cast<int>(u % 10)));
      u /= 10;
    } while (u);
    return v < 0 ? "-" + s : s;
  }

  struct FileArg
  {
    std::filesystem::path          path;
    std::optional<audio::FileType> type;  // from -t
  };

  struct Options
  {
    bool                           verbose = true;
    unsigned                       threads = 0;  // 0: all hardware threads
    std::optional<audio::Encoding> wavEncoding;
    double                         gainDb     = 0.0;
    std::uint32_t                  sampleRate = 0;  // 0: from inputs
    bool                           gainSet    = false;
    bool                           exact      = false;
    std::optional<int>             shift;
    std::optional<conv::Rounding>  rounding;
    std::array<FileArg, 3>         files;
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
        if (nFiles == opt.files.size())
          throw UsageError("Too many file names");
        opt.files[nFiles++] = { arg, std::exchange(pendingType, std::nullopt) };
      }
      else if (arg == "-q")
        opt.verbose = false;
      else if (arg == "-j")
      {
        opt.threads = parseNumber<unsigned>(valueOf(), "thread count");
        if (opt.threads == 0)
          throw UsageError("Invalid thread count '0'");
      }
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
      else if (arg == "-g")
      {
        opt.gainDb  = parseNumber<double>(valueOf(), "gain");
        opt.gainSet = true;
      }
      else if (arg == "-x")
        opt.exact = true;
      else if (arg == "-s")
      {
        opt.shift = parseNumber<int>(valueOf(), "shift");
        if (*opt.shift < conv::kMinShift || *opt.shift > conv::kMaxShift)
          throw UsageError(std::format("Shift must be within {}..{}", conv::kMinShift, conv::kMaxShift));
      }
      else if (arg == "-R")
      {
        std::string_view const m = valueOf();
        opt.rounding             = conv::parseRounding(m);
        if (!opt.rounding)
          throw UsageError(std::format("Unknown rounding mode '{}' (even, up or floor)", m));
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
    if (nFiles != opt.files.size())
      throw UsageError("Wrong number of arguments!");
    if (!opt.exact && (opt.shift || opt.rounding))
      throw UsageError("-s and -R need exact integer mode (-x)");
    if (opt.exact && opt.gainSet)
      throw UsageError("-g is not available in exact integer mode; use -s to scale by powers of 2");
    if (opt.exact && opt.wavEncoding && audio::isFloat(*opt.wavEncoding))
      throw UsageError("Exact integer mode needs an integer output encoding");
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

  // output type: -t, else file extension, else f8; WAV encoding from -e, else f32
  // (exact mode: else the signal's integer encoding)
  audio::FileType outputType(Options const &opt, audio::Encoding signalEncoding)
  {
    FileArg const    &out = opt.files[2];
    std::string const ext = out.path.extension().string();
    std::string_view  e   = ext;
    e.remove_prefix(e.empty() ? 0 : 1);
    audio::FileType type = out.type.value_or(audio::parseFileType(e).value_or(audio::FileType {}));
    if (type.container == audio::Container::Wav)
      type.encoding = opt.wavEncoding.value_or(opt.exact ? wavIntegerEncoding(signalEncoding) : audio::Encoding::F32);
    else if (opt.wavEncoding)
      throw UsageError(std::format("-e only applies to WAV output; '{}' is a headerless {} file", out.path.string(),
                                   audio::name(type.encoding)));
    return type;
  }

  struct Job
  {
    Options const   &opt;
    audio::Reader   &signal;
    audio::Reader   &kernel;
    bool             swap;
    std::uint32_t    rate;
    audio::FileType  outType;
    conv::StreamPlan plan;
  };

  template <conv::Sample T>
  conv::StreamPlan makePlan(Job const &job)
  {
    auto const &sf = job.signal.format();
    auto const &kf = job.kernel.format();
    try
    {
      return conv::planStream<T>(sf.frames, kf.frames, job.opt.threads, sf.channels, kf.channels);
    }
    catch (std::invalid_argument const &)
    {
      throw Error(std::format("Cannot combine {} and {} channels (must be equal, or one input mono)", sf.channels, kf.channels));
    }
  }

  void printSetup(Job const &job)
  {
    if (!job.opt.verbose)
      return;
    auto const &opt  = job.opt;
    auto const &plan = job.plan;
    auto const &p    = plan.partition;
    print(stdout, " signal: {}: {}{}\n", (job.swap ? opt.files[1] : opt.files[0]).path.string(), job.signal.format().describe(),
          job.swap ? " (files swapped)" : "");
    print(stdout, " kernel: {}: {}\n", (job.swap ? opt.files[0] : opt.files[1]).path.string(), job.kernel.format().describe());
    print(stdout, " output: {}: {}\n", opt.files[2].path.string(),
          audio::Format { job.outType, plan.outputChannels, job.outType.container == audio::Container::Wav ? job.rate : 0,
                          plan.outputSize() }
              .describe());
    print(stdout, " atom size={}, nesting={} ==> partition size={}, blocks={}\n", p.atom, p.nesting, p.size(), plan.blocks);
    print(stdout, " threads={} ({}), RAM buffers={:.1f}MB\n", plan.threads,
          plan.recursionDepth    ? std::format("parallel recursion, depth {}", plan.recursionDepth)
              : plan.threads > 1 ? std::format("parallel blocks, batches of {}", plan.batch)
                                 : std::string("single-threaded"),
          static_cast<double>(plan.bufferBytes()) / 1e6);
  }

  // progress display on stdout, started by start(), ended by finish()
  class Progress
  {
   public:
    explicit Progress(bool verbose)
        : verbose_(verbose)
    {
      if (verbose_)
      {
        print(stdout, "   0%");
        std::fflush(stdout);
        progressLineOpen = true;
      }
    }

    void operator()(std::size_t done, std::size_t total)
    {
      unsigned const now = static_cast<unsigned>(100 * done / total);
      if (verbose_ && now != percent_)
      {
        percent_ = now;
        print(stdout, "\b\b\b\b{:3}%", percent_);
        std::fflush(stdout);
      }
    }

    void finish()
    {
      if (verbose_)
      {
        std::chrono::duration<double> const elapsed = std::chrono::steady_clock::now() - start_;
        print(stdout, " done in {:.2f}sec\n", elapsed.count());
        progressLineOpen = false;
      }
    }

   private:
    bool                                        verbose_;
    unsigned                                    percent_ = 0;
    std::chrono::steady_clock::time_point const start_   = std::chrono::steady_clock::now();
  };

  void runFloat(Job &job)
  {
    job.plan = makePlan<double>(job);
    printSetup(job);

    std::vector<std::vector<double>>     kernelData = job.kernel.readChannels();
    std::vector<std::span<double const>> kernelSpans(kernelData.begin(), kernelData.end());
    audio::Writer                        out(job.opt.files[2].path, job.outType, job.plan.outputChannels, job.rate, job.plan.outputSize(),
                                             std::pow(10.0, job.opt.gainDb / 20.0));

    Progress progress(job.opt.verbose);
    conv::convolveStream(
        job.plan, [&](std::span<double> buf)
        { return job.signal.read(buf); }, kernelSpans,
        [&](std::span<double const> buf)
        { return out.write(buf); }, std::ref(progress));
    out.close();
    progress.finish();

    if (job.opt.verbose)
      print(stdout, " output peak: {:.2f} dBFS\n", 20 * std::log10(out.peak()));
    if (out.clipped())
      print(stderr, " Warning: {} samples clipped (output peak {:+.2f} dBFS); lower the gain with -g or use a float encoding\n",
            out.clipped(), 20 * std::log10(out.peak()));
  }

  // exact integer convolution in T (uint64_t or u128, wrapping), then requantization to the output word
  template <conv::Sample T>
  void runExactIn(Job &job, std::vector<std::vector<std::int64_t>> const &kernelInt, int shift, conv::Rounding rounding,
                  double boundBits)
  {
    auto const &opt = job.opt;
    job.plan        = makePlan<T>(job);
    printSetup(job);

    unsigned const sBits = audio::bitsPerSample(job.signal.format().type.encoding);
    unsigned const kBits = audio::bitsPerSample(job.kernel.format().type.encoding);
    unsigned const oBits = audio::bitsPerSample(job.outType.encoding);
    int const      unity = static_cast<int>(sBits + kBits) - 1 - static_cast<int>(oBits);
    if (opt.verbose)
      print(stdout, " exact integer mode: {}-bit accumulator (result bound 2^{:.1f}), shift {} ({}), rounding {}\n",
            8 * sizeof(T), boundBits, shift, shift == unity ? "unity" : "explicit", conv::name(rounding));

    // kernel as T: two's complement, wrapping
    std::vector<std::vector<T>> kernelData;
    for (auto const &ch : kernelInt)
    {
      auto &k = kernelData.emplace_back(ch.size());
      std::ranges::transform(ch, k.begin(), [](std::int64_t v)
                             { return static_cast<T>(v); });
    }
    std::vector<std::span<T const>> kernelSpans(kernelData.begin(), kernelData.end());

    audio::Writer             out(opt.files[2].path, job.outType, job.plan.outputChannels, job.rate, job.plan.outputSize());
    std::vector<std::int64_t> ioBuffer;
    conv::i128                minValue = 0, maxValue = 0;

    Progress progress(opt.verbose);
    conv::convolveStream<T>(
        job.plan,
        [&](std::span<T> buf)
        {
          ioBuffer.resize(buf.size());
          std::size_t const frames = job.signal.readInt(ioBuffer);
          std::ranges::transform(ioBuffer, buf.begin(), [](std::int64_t v)
                                 { return static_cast<T>(v); });
          return frames;
        },
        kernelSpans,
        [&](std::span<T const> buf)
        {
          ioBuffer.resize(buf.size());
          for (std::size_t i = 0; i < buf.size(); ++i)
          {
            conv::i128 const v = conv::toSigned(buf[i]);
            minValue           = std::min(minValue, v);
            maxValue           = std::max(maxValue, v);
            ioBuffer[i]        = conv::requantize(v, shift, rounding);
          }
          return out.writeInt(ioBuffer);
        },
        std::ref(progress));
    out.close();
    progress.finish();

    int const minShift = conv::minimalShift(minValue, maxValue, oBits, rounding);
    if (opt.verbose)
    {
      double const peak = static_cast<double>(std::max(maxValue, -minValue));
      print(stdout, " exact result range [{}, {}]: peak {:.2f} dBFS at unity; smallest clip-free shift: {}\n",
            toString(minValue), toString(maxValue),
            20 * std::log10(peak / std::ldexp(1.0, static_cast<int>(sBits + kBits) - 2)), minShift);
    }
    if (out.clipped())
      print(stderr, " Warning: {} samples clipped; the smallest clip-free shift is -s {}\n", out.clipped(), minShift);
  }

  void runExact(Job &job, std::optional<int> shiftOpt, conv::Rounding rounding)
  {
    auto const &sf = job.signal.format();
    auto const &kf = job.kernel.format();
    for (auto const &[f, what] : { std::pair { &sf, "signal" }, std::pair { &kf, "kernel" } })
      if (audio::isFloat(f->type.encoding))
        throw Error(std::format("Exact integer mode needs integer inputs; the {} is {}", what, audio::name(f->type.encoding)));
    if (audio::isFloat(job.outType.encoding))
      throw Error(std::format("Exact integer mode needs an integer output; '{}' is {}", job.opt.files[2].path.string(),
                              audio::name(job.outType.encoding)));

    unsigned const sBits = audio::bitsPerSample(sf.type.encoding);
    unsigned const kBits = audio::bitsPerSample(kf.type.encoding);
    unsigned const oBits = audio::bitsPerSample(job.outType.encoding);
    int const      shift = shiftOpt.value_or(static_cast<int>(sBits + kBits) - 1 - static_cast<int>(oBits));

    // exact bound of every result value: max |signal| * max over kernel channels of sum |kernel|
    auto const kernelInt = job.kernel.readChannelsInt();
    conv::u128 maxSum    = 0;
    for (auto const &ch : kernelInt)
    {
      conv::u128 sum = 0;
      for (std::int64_t v : ch)
        sum += static_cast<std::uint64_t>(v < 0 ? -v : v);
      maxSum = std::max(maxSum, sum);
    }
    conv::u128 const bound     = (conv::u128 { 1 } << (sBits - 1)) * maxSum;
    double const     boundBits = bound ? std::log2(static_cast<double>(bound)) : 0.0;

    if (bound < (conv::u128 { 1 } << 63))
      runExactIn<std::uint64_t>(job, kernelInt, shift, rounding, boundBits);
    else
      runExactIn<conv::u128>(job, kernelInt, shift, rounding, boundBits);
  }

  void run(Options const &opt)
  {
    audio::Reader a(opt.files[0].path, opt.files[0].type);
    audio::Reader b(opt.files[1].path, opt.files[1].type);

    std::error_code ec;
    for (auto const &in : { opt.files[0].path, opt.files[1].path })
      if (std::filesystem::equivalent(in, opt.files[2].path, ec))
        throw Error(std::format("Output file '{}' is also an input file", opt.files[2].path.string()));

    // the longer input is streamed as the signal, the shorter one is held in memory as the kernel
    bool const     swap   = b.format().frames > a.format().frames;
    audio::Reader &signal = swap ? b : a;
    audio::Reader &kernel = swap ? a : b;
    auto const    &sf     = signal.format();
    auto const    &kf     = kernel.format();

    if (sf.sampleRate && kf.sampleRate && sf.sampleRate != kf.sampleRate)
      print(stderr, " Warning: sample rates differ ({} Hz and {} Hz)\n", sf.sampleRate, kf.sampleRate);
    std::uint32_t const rate = opt.sampleRate ? opt.sampleRate
        : sf.sampleRate                       ? sf.sampleRate
        : kf.sampleRate                       ? kf.sampleRate
                                              : 48000;

    Job job { opt, signal, kernel, swap, rate, outputType(opt, sf.type.encoding), {} };
    if (opt.exact)
      runExact(job, opt.shift, opt.rounding.value_or(conv::Rounding::Even));
    else
      runFloat(job);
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
    if (progressLineOpen)
      print(stdout, "\n");
    reportError(e.what());
  }
  return 3;
}
