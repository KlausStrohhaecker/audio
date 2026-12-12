#include "audio_file.hpp"
#include "convolver.hpp"

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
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
  constexpr std::string_view kVersion = " -- convolve V2.1 -- \n";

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
        "  -r <Hz>    sample rate written to WAV output (default: from WAV inputs, else 48000)\n";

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
        opt.gainDb = parseNumber<double>(valueOf(), "gain");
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
    return opt;
  }

  // output type: -t, else file extension, else f8; WAV encoding from -e (default f32)
  audio::FileType outputType(Options const &opt)
  {
    FileArg const    &out = opt.files[2];
    std::string const ext = out.path.extension().string();
    std::string_view  e   = ext;
    e.remove_prefix(e.empty() ? 0 : 1);
    audio::FileType type = out.type.value_or(audio::parseFileType(e).value_or(audio::FileType {}));
    if (type.container == audio::Container::Wav)
      type.encoding = opt.wavEncoding.value_or(audio::Encoding::F32);
    else if (opt.wavEncoding)
      throw UsageError(std::format("-e only applies to WAV output; '{}' is a headerless {} file", out.path.string(),
                                   audio::name(type.encoding)));
    return type;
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
    std::uint32_t const rate = opt.sampleRate ? opt.sampleRate : sf.sampleRate ? sf.sampleRate
        : kf.sampleRate                                                        ? kf.sampleRate
                                                                               : 48000;

    conv::StreamPlan plan;
    try
    {
      plan = conv::planStream(sf.frames, kf.frames, opt.threads, sf.channels, kf.channels);
    }
    catch (std::invalid_argument const &)
    {
      throw Error(std::format("Cannot combine {} and {} channels (must be equal, or one input mono)", sf.channels, kf.channels));
    }

    audio::FileType const outType = outputType(opt);
    if (opt.verbose)
    {
      auto const &p = plan.partition;
      print(stdout, " signal: {}: {}{}\n", (swap ? opt.files[1] : opt.files[0]).path.string(), sf.describe(),
            swap ? " (files swapped)" : "");
      print(stdout, " kernel: {}: {}\n", (swap ? opt.files[0] : opt.files[1]).path.string(), kf.describe());
      print(stdout, " output: {}: {}\n", opt.files[2].path.string(),
            audio::Format { outType, plan.outputChannels, outType.container == audio::Container::Wav ? rate : 0, plan.outputSize() }
                .describe());
      print(stdout, " atom size={} (max {}), nesting={} ==> partition size={}, blocks={}\n", p.atom, conv::kMaxAtom,
            p.nesting, p.size(), plan.blocks);
      print(stdout, " threads={} ({}), RAM buffers={:.1f}MB\n", plan.threads,
            plan.recursionDepth    ? std::format("parallel recursion, depth {}", plan.recursionDepth)
                : plan.threads > 1 ? std::format("parallel blocks, batches of {}", plan.batch)
                                   : std::string("single-threaded"),
            static_cast<double>(plan.bufferBytes()) / 1e6);
    }

    auto const                           start      = std::chrono::steady_clock::now();
    std::vector<std::vector<double>>     kernelData = kernel.readChannels();
    std::vector<std::span<double const>> kernelSpans(kernelData.begin(), kernelData.end());

    audio::Writer out(opt.files[2].path, outType, plan.outputChannels, rate, plan.outputSize(),
                      std::pow(10.0, opt.gainDb / 20.0));

    unsigned percent = 0;
    if (opt.verbose)
    {
      print(stdout, "   0%");
      std::fflush(stdout);
      progressLineOpen = true;
    }
    conv::convolveStream(
        plan, [&](std::span<double> buf)
        { return signal.read(buf); }, kernelSpans,
        [&](std::span<double const> buf)
        { return out.write(buf); },
        [&](std::size_t done, std::size_t total)
        {
          unsigned const now = static_cast<unsigned>(100 * done / total);
          if (opt.verbose && now != percent)
          {
            percent = now;
            print(stdout, "\b\b\b\b{:3}%", percent);
            std::fflush(stdout);
          }
        });
    out.close();

    if (opt.verbose)
    {
      std::chrono::duration<double> const elapsed = std::chrono::steady_clock::now() - start;
      print(stdout, " done in {:.2f}sec\n", elapsed.count());
      progressLineOpen = false;
      print(stdout, " output peak: {:.2f} dBFS\n", 20 * std::log10(out.peak()));
    }
    if (out.clipped())
      print(stderr, " Warning: {} samples clipped (output peak {:+.2f} dBFS); lower the gain with -g or use a float encoding\n",
            out.clipped(), 20 * std::log10(out.peak()));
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
