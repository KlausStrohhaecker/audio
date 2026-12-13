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
#include <optional>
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
        "  set-blocksize <frames> [fft <size>]\n"
        "  set-blocksize <f>Hz [dev <band>] [fft <size>]\n"
        "                           block size for the next start: the period of the signal in frames.\n"
        "                           With 'fft <size>': the smallest whole number of periods that covers\n"
        "                           an FFT of <size> (best for spectrum analysis), e.g. 96 fft 32ki = 32832.\n"
        "                           Multipliers: ki Mi Gi (2^10 2^20 2^30) and k M G (10^3 10^6 10^9),\n"
        "                           e.g. 64ki = 65536, 48k = 48000. <f>Hz: a test tone; within the band\n"
        "                           (default 1 %; e.g. dev 0.5, dev 2%, dev 0.5Hz, dev 0 = exactly <f>),\n"
        "                           the tone with as many decimals as <f> whose block is shortest (with\n"
        "                           fft: closest to the FFT size) is picked and printed: set the generator\n"
        "                           to it. Suffix 'ms' or 's': a time at the stream's sample rate, e.g.\n"
        "                           100ms. A different size restarts a started averaging from block 1\n"
        "                           (like reset)\n"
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
  struct Tone
  {
    tda::ToneBlock block;
    std::uint32_t  rate;
    tda::Decimal   used {}, asked {};  // as picked and as given (used.m == 0: unknown)
    tda::Deviation dev {};
    std::uint64_t  fft = 0;
    double         frequency() const
    {
      return static_cast<double>(block.cycles) * rate / static_cast<double>(block.frames);
    }
  };

  void storeTone(tda::shm::Block &shm, Tone const *t)
  {
    shm.tonePeriod.store(0, std::memory_order_release);
    if (!t)
      return;
    shm.toneCycles.store(t->block.cycles, std::memory_order_relaxed);
    shm.toneRate.store(t->rate, std::memory_order_relaxed);
    shm.toneUsed.store(t->used.m, std::memory_order_relaxed);
    shm.toneAsked.store(t->asked.m, std::memory_order_relaxed);
    shm.toneDecimals.store(t->used.decimals, std::memory_order_relaxed);
    shm.devValue.store(t->dev.value.m, std::memory_order_relaxed);
    shm.devDecimals.store(t->dev.value.decimals, std::memory_order_relaxed);
    shm.devHz.store(t->dev.hz, std::memory_order_relaxed);
    shm.toneFft.store(t->fft, std::memory_order_relaxed);
    shm.tonePeriod.store(t->block.frames, std::memory_order_release);
  }

  std::optional<Tone> loadTone(tda::shm::Block const &shm)
  {
    Tone t {};
    t.block.frames = shm.tonePeriod.load(std::memory_order_acquire);
    if (t.block.frames == 0)
      return std::nullopt;
    t.block.cycles   = shm.toneCycles.load(std::memory_order_relaxed);
    t.rate           = shm.toneRate.load(std::memory_order_relaxed);
    unsigned const d = shm.toneDecimals.load(std::memory_order_relaxed);
    t.used           = { shm.toneUsed.load(std::memory_order_relaxed), d };
    t.asked          = { shm.toneAsked.load(std::memory_order_relaxed), d };
    t.dev            = { { shm.devValue.load(std::memory_order_relaxed), shm.devDecimals.load(std::memory_order_relaxed) },
                         shm.devHz.load(std::memory_order_relaxed) != 0 };
    t.fft            = shm.toneFft.load(std::memory_order_relaxed);
    return t;
  }

  // For a tone kept as given (dev 0, or a band too narrow): the best tone within the default band, if its
  // block is shorter, as tda does. Empty otherwise.
  std::string toneHint(tda::Decimal asked, tda::Decimal used, std::uint64_t block, std::uint32_t rate, std::uint64_t fft)
  {
    if (used.m != asked.m)
      return {};
    auto const h = tda::chooseTone(asked, rate, { { 1, 0 }, false }, fft);
    if (!h || h->f.m == asked.m || h->block >= block)
      return {};
    return std::format("hint: {} Hz ({:+.3g} %, best with dev 1 %) would need a block of only {} frames: set-blocksize {}Hz{}\n",
                       tda::decimalText(h->f), (static_cast<double>(h->f.m) - static_cast<double>(asked.m)) / static_cast<double>(asked.m) * 100,
                       h->block, tda::decimalText(h->f), fft ? std::format(" fft {}", fft) : std::string());
  }

  // what chooseTone found, for the user to set in the generator
  std::string toneReport(tda::Decimal asked, tda::ToneChoice const &c, std::uint32_t rate, std::uint64_t fft)
  {
    std::string t;
    auto const  exact = tda::blockForTone(asked, rate);
    if (c.low.m == c.high.m)
      t = std::format("{} Hz, as given (dev 0)\n", tda::decimalText(asked));
    else if (c.f.m == asked.m)
      t = std::format("{} Hz: the best tone in {} .. {} Hz\n", tda::decimalText(asked), tda::decimalText(c.low), tda::decimalText(c.high));
    else
    {
      double const off = (static_cast<double>(c.f.m) - static_cast<double>(asked.m)) / static_cast<double>(asked.m) * 100;
      t                = std::format("{} Hz would need a block of {}; in {} .. {} Hz, {} Hz ({:+.3g} %) gives the shortest block\n", tda::decimalText(asked),
                      exact ? std::format("{} frames", exact->frames) : std::string("more than 2^64 frames"), tda::decimalText(c.low),
                                     tda::decimalText(c.high), tda::decimalText(c.f), off);
      t += std::format(">>> set the generator to {} Hz\n", tda::decimalText(c.f));
    }
    t += std::format("{} Hz at {} Hz repeats exactly every {} frames ({} cycle(s))\n", tda::decimalText(c.f), rate, c.tone.frames, c.tone.cycles);
    if (fft)
      t += std::format("{} period(s) of {} frames{} cover the FFT of {}\n", c.block / c.tone.frames, c.tone.frames, tda::periodText(c.tone.frames, rate),
                       fft);
    return t;
  }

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
        throw Failure { std::format("invalid block size '{}' (a whole number of frames, e.g. 65536, 64ki, 48k; a time: 100ms, 1.5s; or a tone: 1000.37Hz)", s) };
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
    t += std::format("  settings:  block {} frames{}, skip {} block(s), {}{}{}\n", nextB, tda::periodText(nextB, s.rate), nextK,
                     run ? "started" : "stopped", bypass ? ", bypass on" : "", hold ? ", hold on" : "");
    if (auto const tone = loadTone(shm))
    {
      // the frequency as picked, with its decimals: paste it into the generator
      std::string const f = tone->used.m ? tda::decimalText(tone->used) : std::format("{}", tone->frequency());
      std::string       asked;
      std::string const band = std::format("dev {}{}", tda::decimalText(tone->dev.value), tone->dev.hz ? " Hz" : " %");
      if (tone->used.m && tone->asked.m != tone->used.m)
        asked = std::format(" (picked for {} Hz with {}, {:+.3g} %)", tda::decimalText(tone->asked), band,
                            (static_cast<double>(tone->used.m) - static_cast<double>(tone->asked.m)) / static_cast<double>(tone->asked.m) * 100);
      else if (tone->used.m && tone->dev.value.m)
        asked = std::format(" (best with {})", band);
      if (s.rate && s.rate != tone->rate)
        t += std::format("  tone:      {} Hz{}, set for {} Hz; the stream runs at {} Hz: set the block size again\n", f, asked, tone->rate, s.rate);
      else if (nextB % tone->block.frames == 0)
      {
        t += std::format("  tone:      {} Hz{}: {} cycle(s) per block{}\n", f, asked, nextB / tone->block.frames * tone->block.cycles,
                         nextB == tone->block.frames ? std::string()
                                                     : std::format(" ({} x {} cycle(s) in {} frames)", nextB / tone->block.frames,
                                                                   tone->block.cycles, tone->block.frames));
        if (tone->used.m)
          if (auto const h = toneHint(tone->asked, tone->used, nextB, tone->rate, tone->fft); !h.empty())
            t += "  " + h.substr(0, 4) + ":      " + h.substr(6);
      }
    }

    bool const active = running && s.state != tda::shm::State::Idle && s.state != tda::shm::State::Error;
    if (!active)
      return t;
    if (s.blockSize != nextB || s.skipBlocks != nextK)
      t += std::format("  in use:    block {} frames{}, skip {} block(s) (start or reset applies the settings)\n", s.blockSize,
                       tda::periodText(s.blockSize, s.rate), s.skipBlocks);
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
          throw Failure { std::format("{} needs a value", commands[i]) };
        return commands[++i];
      };

      if (cmd == "set-blocksize")
      {
        std::string_view const        text = value();
        std::uint64_t                 fft  = 0;
        std::optional<tda::Deviation> dev;
        while (i + 1 < commands.size() && (commands[i + 1] == "fft" || commands[i + 1] == "dev"))
        {
          bool const             isFft = commands[++i] == "fft";
          std::string_view const v     = value();
          if (isFft)
          {
            auto const f = tda::parseCount(v);
            if (!f || *f == 0)
              throw Failure { std::format("invalid FFT size '{}'", v) };
            fft = *f;
          }
          else if (!(dev = tda::parseDeviation(v)))
            throw Failure { std::format("invalid deviation '{}' (a percentage, e.g. 1 or 0.5%, or a frequency, e.g. 0.5Hz)", v) };
        }

        std::uint32_t const rate = shm->readStatus().rate;
        std::optional<Tone> tone;
        std::uint64_t       b = 0;
        if (text.ends_with("Hz"))  // a test tone: the nearby tone with the shortest block
        {
          if (rate == 0)
            throw Failure { "the sample rate is not known yet (no stream has run): give the block size in frames" };
          auto const f = tda::parseDecimal(text.substr(0, text.size() - 2));
          if (!f || f->m == 0)
            throw Failure { std::format("invalid frequency '{}' (e.g. 1000Hz, 1000.20Hz, 1.5kHz)", text) };
          auto const d = dev.value_or(tda::Deviation { { 1, 0 }, false });
          auto const c = tda::chooseTone(*f, rate, d, fft);
          if (!c)
            throw Failure { std::format("no usable tone within {}{} of {} Hz at {} Hz (a band of more than {} frequencies is refused: narrow it, "
                                        "or use fewer decimals)",
                                        tda::decimalText(d.value), d.hz ? " Hz" : " %", tda::decimalText(*f), rate, tda::kMaxToneCandidates) };
          print(stdout, "{}", toneReport(*f, *c, rate, fft));
          print(stdout, "{}", toneHint(*f, c->f, c->block, rate, fft));
          tone = Tone { c->tone, rate, c->f, *f, d, fft };
          b    = c->block;
        }
        else
        {
          if (dev)
            throw Failure { "dev needs the block size as a frequency, e.g. set-blocksize 1000.20Hz dev 1" };
          b = parseBlockSize(text, *shm);
          if (b == 0)
            throw Failure { "the block size must be > 0" };
          if (fft)
          {
            auto const block = tda::blockForFft(b, fft);
            if (!block)
              throw Failure { "block size too large" };
            print(stdout, "{} period(s) of {} frames{} cover the FFT of {}\n", *block / b, b, tda::periodText(b, rate), fft);
            b = *block;
          }
        }
        if (auto const st = shm->readStatus(); st.channels && b > (std::uint64_t { 64 } << 20) / 32 / st.channels)
          print(stdout, "note: averaging {} channel(s) at this block size needs about {} MB of memory\n", st.channels,
                (b * st.channels * 32 + (1 << 20) - 1) >> 20);  // 32 bytes per sample: sum (i128) or sum + compensation, mean, m2
        storeTone(*shm, tone ? &*tone : nullptr);
        bool const changed = shm->blockSize.exchange(b) != b;
        print(stdout, "block size {} frames{}\n", b, tda::periodText(b, rate));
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
