#include "convolver.hpp"

#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
  constexpr std::string_view kVersion = " -- convolve V2.0 -- \n";

  constexpr std::string_view kUsage
      = " Usage: convolve  [-q]  [-j <threads>]  <signal-file-1>  <signal-file-2>  <output-file>\n"
        "  file format for all is 'plain array of double' (8 bytes per value)\n"
        "  -q : quiet operation\n"
        "  -j : number of worker threads (default: all hardware threads)\n";

  bool progressLineOpen = false;  // a progress line without line feed is on stdout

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

  struct FileCloser
  {
    void operator()(std::FILE *f) const noexcept
    {
      std::fclose(f);
    }
  };
  using File = std::unique_ptr<std::FILE, FileCloser>;

  struct Options
  {
    bool                            verbose = true;
    unsigned                        threads = 0;  // 0: all hardware threads
    std::array<std::string_view, 3> files;
  };

  Options parseArgs(std::span<char *const> args)
  {
    Options     opt;
    std::size_t i = 1;
    for (; i < args.size() && args[i][0] == '-' && args[i][1] != '\0'; ++i)
    {
      std::string_view const arg = args[i];
      if (arg == "-q")
        opt.verbose = false;
      else if (arg == "-j" && i + 1 < args.size())
      {
        std::string_view const n = args[++i];
        auto const [end, ec]     = std::from_chars(n.data(), n.data() + n.size(), opt.threads);
        if (ec != std::errc {} || end != n.data() + n.size() || opt.threads == 0)
          throw UsageError(std::format("Invalid thread count '{}'", n));
      }
      else
        throw UsageError(std::format("Unknown option '{}'", arg));
    }
    if (args.size() - i != opt.files.size())
      throw UsageError("Wrong number of arguments!");
    for (auto &f : opt.files)
      f = args[i++];
    return opt;
  }

  struct Input
  {
    File        file;
    std::size_t count;  // number of values
  };

  Input openInput(std::filesystem::path const &path, std::string_view what)
  {
    std::error_code ec;
    auto const      bytes = std::filesystem::file_size(path, ec);
    if (ec)
      throw Error(std::format("Could not open {} file '{}' ({})", what, path.string(), ec.message()));
    if (bytes == 0 || bytes % sizeof(double) != 0)
      throw Error(std::format("Wrong {} file size {} bytes (must be > 0 and a multiple of {})", what, bytes, sizeof(double)));

    File file { std::fopen(path.c_str(), "rb") };
    if (!file)
      throw Error(std::format("Could not open {} file '{}'", what, path.string()));
    return { std::move(file), bytes / sizeof(double) };
  }

  void run(Options const &opt)
  {
    Input a = openInput(opt.files[0], "signal-1");
    Input b = openInput(opt.files[1], "signal-2");

    // the larger input is streamed as the signal, the smaller one is held in memory as the kernel
    bool const swap   = b.count > a.count;
    Input     &signal = swap ? b : a;
    Input     &kernel = swap ? a : b;

    std::vector<double> kernelData(kernel.count);
    if (std::fread(kernelData.data(), sizeof(double), kernelData.size(), kernel.file.get()) != kernelData.size())
      throw Error("Read error on kernel file");
    kernel.file.reset();

    File out { std::fopen(std::string(opt.files[2]).c_str(), "wb") };
    if (!out)
      throw Error(std::format("Could not open output file for writing '{}'", opt.files[2]));

    conv::StreamPlan const plan = conv::planStream(signal.count, kernel.count, opt.threads);
    if (opt.verbose)
    {
      auto const &p = plan.partition;
      print(stdout, " signal={} kernel={}{}, output={}, atom size={} (max {}), nesting={}\n",
            plan.signalSize, plan.kernelSize, swap ? " (files swapped)" : "", plan.outputSize(),
            p.atom, conv::kMaxAtom, p.nesting);
      print(stdout, " ==> partition size={}, blocks={}, threads={} ({}), RAM buffers={:.1f}MB\n",
            p.size(), plan.blocks, plan.threads,
            plan.recursionDepth ? std::format("parallel recursion, depth {}", plan.recursionDepth) : plan.threads > 1 ? std::format("parallel blocks, batches of {}", plan.batch)
                                                                                                                      : std::string("single-threaded"),
            static_cast<double>(plan.bufferBytes()) / 1e6);
      print(stdout, "   0%");
      progressLineOpen = true;
      std::fflush(stdout);
    }

    auto const start   = std::chrono::steady_clock::now();
    unsigned   percent = 0;
    conv::convolveStream(
        plan,
        [&](std::span<double> buf)
        { return std::fread(buf.data(), sizeof(double), buf.size(), signal.file.get()); },
        kernelData,
        [&](std::span<double const> buf)
        { return std::fwrite(buf.data(), sizeof(double), buf.size(), out.get()); },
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

    if (std::fclose(out.release()) != 0)
      throw Error("Could not write output file (disk full?)");

    if (opt.verbose)
    {
      std::chrono::duration<double> const elapsed = std::chrono::steady_clock::now() - start;
      print(stdout, " done in {:.2f}sec\n", elapsed.count());
      progressLineOpen = false;
    }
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
