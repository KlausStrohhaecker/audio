// tda-ctrl: controls the ALSA "tda" (time-domain averaging) plugin through shared memory and shows its status.
//
//   tda-ctrl set-blocksize 65536 set-skip 2 start     commands run in order
//   tda-ctrl status -f                                    follow the status

#include "report.hpp"
#include "tda_shm.hpp"
#include "units.hpp"

#include <alsa/asoundlib.h>

#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{
  volatile std::sig_atomic_t stopRequested = 0;

  void onSignal(int)
  {
    stopRequested = 1;
  }

  constexpr std::string_view kUsage
      = "Usage: tda-ctrl [-n <name>] <command> [<command> ...]\n"
        "  Controls the ALSA \"tda\" (time-domain averaging) plugin. Commands run in the given order.\n"
        "\n"
        "Commands:\n"
        "  set-blocksize <frames>   block size for the next start: the period of the signal in frames.\n"
        "                           Multipliers: ki Mi Gi (2^10 2^20 2^30) and k M G (10^3 10^6 10^9),\n"
        "                           e.g. 64ki = 65536, 48k = 48000. Suffix 'ms' or 's': a time at the\n"
        "                           stream's sample rate, e.g. 100ms. A different size restarts a\n"
        "                           started averaging from block 1 (like reset)\n"
        "  set-skip <blocks>        initial blocks to discard at the next start (default 0)\n"
        "  start                    start averaging with the current settings (restarts it if running)\n"
        "  stop                     stop averaging: the plugin passes the input through again\n"
        "  reset                    stop, then start: averaging starts over from block 1\n"
        "  bypass [on|off]          on: output the input while the averaging continues in the background;\n"
        "                           off: output the average again (default: on)\n"
        "  hold [on|off]            on: pause the averaging at the next block boundary; the output stays\n"
        "                           the average reached so far. off: resume at the next block boundary\n"
        "                           (default: on). start, stop and reset end a hold\n"
        "  status                   show settings, progress and noise estimate (default command)\n"
        "  status -f                ... and keep updating it until Ctrl-C\n"
        "\n"
        "Options:\n"
        "  -n <name>   shared-memory block, matches 'name' in the plugin config (default: default)\n"
        "  -h, --help  show this help\n";

  template <class... Args>
  void print(std::FILE *f, std::format_string<Args...> fmt, Args &&...args)
  {
    std::string const s = std::format(fmt, std::forward<Args>(args)...);
    std::fwrite(s.data(), 1, s.size(), f);
  }

  struct Failure
  {
    std::string message;
  };

  std::uint64_t parseCount(std::string_view s, std::string_view what)
  {
    std::uint64_t v {};
    auto const [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc {} || end != s.data() + s.size())
      throw Failure { std::format("invalid {} '{}'", what, s) };
    return v;
  }

  // frames, or a time with 'ms' / 's' suffix converted at the stream's rate
  std::uint64_t parseBlockSize(std::string_view s, tda::shm::Block const &shm)
  {
    double scale = 0;
    if (s.ends_with("ms"))
    {
      scale = 1e-3;
      s.remove_suffix(2);
    }
    else if (s.ends_with("s"))
    {
      scale = 1;
      s.remove_suffix(1);
    }
    if (scale == 0)
    {
      auto const b = tda::parseCount(s);
      if (!b)
        throw Failure { std::format("invalid block size '{}' (a whole number of frames, e.g. 65536, 64ki, 48k; or a time: 100ms, 1.5s)", s) };
      return *b;
    }

    double t {};
    auto const [end, ec] = std::from_chars(s.data(), s.data() + s.size(), t);
    if (ec != std::errc {} || end != s.data() + s.size() || !(t > 0))
      throw Failure { std::format("invalid block time '{}'", s) };
    std::uint32_t const rate = shm.readStatus().rate;
    if (rate == 0)
      throw Failure { "the sample rate is not known yet (no stream has run): give the block size in frames" };
    double const frames = t * scale * rate;
    if (std::abs(frames - std::round(frames)) > 1e-6)
      print(stderr, "note: {} s at {} Hz is {:.3f} frames, rounded to {}\n", t * scale, rate, frames, std::llround(frames));
    return static_cast<std::uint64_t>(std::llround(frames));
  }

  std::string_view stateName(tda::shm::State s)
  {
    switch (s)
    {
      case tda::shm::State::Idle:
        return "idle (pass-through)";
      case tda::shm::State::Skipping:
        return "skipping initial blocks (pass-through)";
      case tda::shm::State::First:
        return "collecting the first block (pass-through)";
      case tda::shm::State::Averaging:
        return "averaging";
      case tda::shm::State::Error:
        return "error (pass-through)";
    }
    return "?";
  }

  std::string_view errorText(tda::shm::Error e)
  {
    switch (e)
    {
      case tda::shm::Error::None:
        return "";
      case tda::shm::Error::NoBlockSize:
        return "no block size set (set-blocksize, then start)";
      case tda::shm::Error::TooLarge:
        return "block size too large for this system";
      case tda::shm::Error::NoMemory:
        return "not enough memory for this block size";
      case tda::shm::Error::Format:
        return "sample format not supported";
    }
    return "?";
  }

  std::string frameTime(std::uint64_t frames, std::uint32_t rate)
  {
    return rate ? std::format(" ({:.3f} s)", static_cast<double>(frames) / rate) : std::string();
  }

  bool streamRunning(tda::shm::Block const &shm)
  {
    std::uint32_t const before = shm.frames.load(std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    return shm.frames.load(std::memory_order_relaxed) != before;
  }

  std::string statusText(tda::shm::Block const &shm, std::string const &name, bool running)
  {
    auto const          s     = shm.readStatus();
    bool const          run   = shm.run.load() != 0;
    std::uint64_t const nextB = shm.blockSize.load(), nextK = shm.skipBlocks.load();

    std::string t = std::format("tda '{}': {}{}\n", name, running ? stateName(s.state) : "no stream running",
                                running ? "" : (run ? " (averaging starts with the next stream)" : ""));
    if (s.error != tda::shm::Error::None && s.state == tda::shm::State::Error)
      t += std::format("  error:     {}\n", errorText(s.error));
    if (s.rate)
      t += std::format("  stream:    {}, {}, {} ch, {} Hz{}\n", s.capture ? "capture" : "playback",
                       snd_pcm_format_name(static_cast<snd_pcm_format_t>(s.format)), s.channels, s.rate, running ? "" : " (last)");
    bool const bypass = shm.bypass.load() != 0, hold = shm.hold.load() != 0;
    t += std::format("  settings:  block {} frames{}, skip {} block(s), {}{}{}\n", nextB, frameTime(nextB, s.rate), nextK,
                     run ? "started" : "stopped", bypass ? ", bypass on" : "", hold ? ", hold on" : "");

    bool const active = running && s.state != tda::shm::State::Idle && s.state != tda::shm::State::Error;
    if (!active)
      return t;
    if (s.blockSize != nextB || s.skipBlocks != nextK)
      t += std::format("  in use:    block {} frames{}, skip {} block(s) (start or reset applies the settings)\n", s.blockSize,
                       frameTime(s.blockSize, s.rate), s.skipBlocks);
    t += std::format("  progress:  {} block(s) averaged, {} skipped, {} held, position {} / {}\n", s.blocks, s.skipped, s.pausedBlocks,
                     s.position, s.blockSize);
    t += std::format("  output:    {}\n", s.bypass ? "input (bypass), the averaging continues in the background" : s.blocks ? "the average"
                                                                                                                            : "input (no complete block yet)");
    t += std::format("  updating:  {}\n", s.paused && hold ? "held: the average is frozen" : s.paused ? "held, resumes at the next block boundary"
                         : hold                                                                       ? "yes, holds at the next block boundary"
                                                                                                      : "yes");
    if (s.blocks == 0)
      return t;
    t += tda::report::averages(s.blocks, "  ");
    if (s.estimates == 0)
      return t + "  (noise estimate needs at least 2 blocks)\n";
    std::vector<tda::NoiseEstimate> est;
    for (unsigned c = 0; c < s.estimates; ++c)
      est.push_back({ s.inputNoise[c], s.residualNoise[c], s.signal[c] });
    t += tda::report::noiseTable(est, "  ");
    if (s.channels > s.estimates)
      t += std::format("  (estimate shown for the first {} channels)\n", s.estimates);
    return t;
  }

  void showStatus(tda::shm::Block const &shm, std::string const &name, bool follow)
  {
    if (!follow)
    {
      print(stdout, "{}", statusText(shm, name, streamRunning(shm)));
      return;
    }
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
    while (!stopRequested)
    {
      bool const running = streamRunning(shm);  // also paces the updates
      print(stdout, "\033[H\033[2J{}\n(Ctrl-C to quit)\n", statusText(shm, name, running));
      std::fflush(stdout);
    }
  }

  int run(std::vector<std::string_view> const &args)
  {
    std::string                   name = "default";
    std::vector<std::string_view> commands;
    for (std::size_t i = 0; i < args.size(); ++i)
    {
      if (args[i] == "-h" || args[i] == "--help")
      {
        print(stdout, "{}", kUsage);
        return 0;
      }
      if (args[i] == "-n")
      {
        if (++i == args.size())
          throw Failure { "-n needs a name" };
        name = args[i];
      }
      else
        commands.push_back(args[i]);
    }
    if (commands.empty())
      commands.push_back("status");

    tda::shm::Block *shm = tda::shm::open(name.c_str());
    if (!shm)
      throw Failure { std::format("cannot map /dev/shm/alsa-tda-{}: {}", name, std::strerror(errno)) };

    for (std::size_t i = 0; i < commands.size(); ++i)
    {
      std::string_view const cmd   = commands[i];
      auto const             value = [&]() -> std::string_view
      {
        if (i + 1 == commands.size())
          throw Failure { std::format("{} needs a value", cmd) };
        return commands[++i];
      };

      if (cmd == "set-blocksize")
      {
        std::uint64_t const b = parseBlockSize(value(), *shm);
        if (b == 0)
          throw Failure { "the block size must be > 0" };
        bool const changed = shm->blockSize.exchange(b) != b;
        print(stdout, "block size {} frames{}\n", b, frameTime(b, shm->readStatus().rate));
        if (changed && shm->run.load() != 0)  // the old average doesn't fit the new block: start over
        {
          shm->hold.store(0, std::memory_order_release);
          shm->startSeq.fetch_add(1, std::memory_order_release);
          print(stdout, "averaging restarted with the new block size\n");
        }
      }
      else if (cmd == "set-skip")
      {
        std::uint64_t const k = parseCount(value(), "number of blocks");
        shm->skipBlocks.store(k);
        print(stdout, "skip {} block(s)\n", k);
      }
      else if (cmd == "start" || cmd == "reset")
      {
        if (shm->blockSize.load() == 0)
          throw Failure { "no block size set: use set-blocksize first" };
        shm->hold.store(0, std::memory_order_release);
        shm->startSeq.fetch_add(1, std::memory_order_release);  // a new run: the plugin starts over from block 1
        shm->run.store(1, std::memory_order_release);
        print(stdout, "averaging {}: block {} frames, skip {} block(s){}\n", cmd == "start" ? "started" : "reset", shm->blockSize.load(),
              shm->skipBlocks.load(), shm->bypass.load() ? ", output bypassed" : "");
      }
      else if (cmd == "stop")
      {
        shm->hold.store(0, std::memory_order_release);
        shm->run.store(0, std::memory_order_release);
        print(stdout, "averaging stopped\n");
      }
      else if (cmd == "bypass" || cmd == "hold")
      {
        bool on = true;
        if (i + 1 < commands.size() && (commands[i + 1] == "on" || commands[i + 1] == "off"))
          on = commands[++i] == "on";
        (cmd == "bypass" ? shm->bypass : shm->hold).store(on ? 1 : 0, std::memory_order_release);
        if (cmd == "bypass")
          print(stdout, "{}\n", on ? "bypass on: output is the input, averaging continues" : "bypass off: output is the average");
        else
          print(stdout, "{}\n", on ? "hold on: averaging pauses at the next block boundary" : "hold off: averaging resumes at the next block boundary");
      }
      else if (cmd == "status")
      {
        bool const follow = i + 1 < commands.size() && commands[i + 1] == "-f";
        i += follow;
        showStatus(*shm, name, follow);
      }
      else
        throw Failure { std::format("unknown command '{}'", cmd) };
    }
    tda::shm::close(shm);
    return 0;
  }
}

int main(int argc, char *argv[])
{
  try
  {
    return run(std::vector<std::string_view>(argv + 1, argv + argc));
  }
  catch (Failure const &f)
  {
    print(stderr, "tda-ctrl: {}\n(tda-ctrl --help shows the commands)\n", f.message);
    return 1;
  }
}
