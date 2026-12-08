// adc-stats: continuously capture from an ALSA device and report, per channel,
// the DC offset (lowpass-filtered signal, normalized to full scale) and the RMS
// level of the highpass-filtered signal in dBFS (0 dBFS = full-scale sine).
// All filters are 2nd-order Linkwitz-Riley with the same crossover (default
// 1 Hz); the RMS is the square root of the lowpass-smoothed squared highpass
// output. Every report shows the current filter outputs.

#include <alsa/asoundlib.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <getopt.h>
#include <string>
#include <unistd.h>
#include <vector>

// 2nd-order Linkwitz-Riley crossover: lowpass and highpass are each a cascade
// of two 1st-order Butterworth sections, i.e. a biquad with Q = 0.5 (RBJ
// cookbook, bilinear transform with prewarping). Both outputs are -6 dB at the
// crossover frequency.
struct Biquad
{
  double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;

  static Biquad linkwitzRiley2(double crossoverHz, double sampleRate, bool highpass)
  {
    const double w0    = 2.0 * M_PI * crossoverHz / sampleRate;
    const double cw    = std::cos(w0);
    const double alpha = std::sin(w0) / (2.0 * 0.5);  // Q = 0.5
    const double a0    = 1.0 + alpha;
    Biquad       c;
    if (highpass)
    {
      c.b0 = (1.0 + cw) / 2.0 / a0;
      c.b1 = -(1.0 + cw) / a0;
    }
    else
    {
      c.b0 = (1.0 - cw) / 2.0 / a0;
      c.b1 = (1.0 - cw) / a0;
    }
    c.b2 = c.b0;
    c.a1 = -2.0 * cw / a0;
    c.a2 = (1.0 - alpha) / a0;
    return c;
  }
};

// Direct form I state of one biquad.
struct BiquadState
{
  double x1 = 0, x2 = 0, y1 = 0, y2 = 0;

  inline double process(const Biquad& c, double x)
  {
    const double y = c.b0 * x + c.b1 * x1 + c.b2 * x2 - c.a1 * y1 - c.a2 * y2;
    x2             = x1;
    x1             = x;
    y2             = y1;
    y1             = y;
    return y;
  }
};

struct ChannelStats
{
  // Filter input is (sample - first sample), exact in integers: the filters
  // never see a large DC step and start out settled, and the lowpass keeps
  // full precision on small DC changes riding on a large offset.
  bool        started = false;
  int64_t     offset  = 0;
  BiquadState lp, hp, ms;
  double      dc     = 0;  // latest lowpass output, offset added back (raw units)
  double      meanSq = 0;  // latest lowpass-smoothed squared highpass output (raw units^2)

  inline void process(const Biquad& lpc, const Biquad& hpc, int64_t v)
  {
    if (!started)
    {
      offset  = v;
      started = true;
    }
    const double x = static_cast<double>(v - offset);
    dc             = lp.process(lpc, x) + static_cast<double>(offset);
    const double y = hp.process(hpc, x);
    // LR2 lowpass is critically damped (no overshoot), so this never goes negative
    meanSq = ms.process(lpc, y * y);
  }
};

static bool g_isTty      = false;  // stdout is a terminal: update the block in place
static bool g_blockShown = false;  // a report block is on screen and may be overwritten

static volatile sig_atomic_t g_stop = 0;

static void onSignal(int)
{
  g_stop = 1;
}

static void usage(const char* prog)
{
  std::fprintf(stderr,
               "Usage: %s [options]\n"
               "  -h <device>   ALSA capture device, e.g. plughw:3,0   (default: default)\n"
               "  -t <ms>       report interval in milliseconds        (default: 100)\n"
               "  -s <rate>     sample rate in Hz                      (default: 48000)\n"
               "  -f <format>   ALSA sample format, e.g. S16_LE, S24_LE, S24_3LE, S32_LE\n"
               "                                                       (default: S32_LE)\n"
               "  -c <n>        number of channels                     (default: 2)\n"
               "  -d <frames>   frames discarded at startup before analysis begins\n"
               "                                                       (default: 50000)\n"
               "  -l <Hz>       crossover of DC lowpass / RMS highpass (default: 1)\n"
               "  -V <volts>    peak input voltage giving 0 dBFS, e.g. 5.6 for a 4 Vrms\n"
               "                nominal input; also shows DC in mV and RMS in µV\n"
               "  --help        show this help\n"
               "\n"
               "Each channel is split by a 2nd-order Linkwitz-Riley crossover (see -l).\n"
               "Each report prints the current lowpass output as DC offset (normalized to\n"
               "full scale, -1.0 .. +1.0, and in dBFS) and the current RMS level in dBFS of\n"
               "the highpass output (squared, smoothed by the same lowpass), so DC and slow\n"
               "drift don't count. 0 dBFS is the RMS of a full-scale sine wave.\n",
               prog);
}

static bool parseDouble(const char* s, double& out)
{
  char* end = nullptr;
  errno     = 0;
  out       = std::strtod(s, &end);
  return errno == 0 && end != s && *end == '\0';
}

static bool parseLong(const char* s, long& out)
{
  char* end = nullptr;
  errno     = 0;
  out       = std::strtol(s, &end, 10);
  return errno == 0 && end != s && *end == '\0';
}

// Decodes one sample of any linear integer ALSA format into a signed value.
struct SampleDecoder
{
  int  bytes    = 0;  // physical bytes per sample
  int  bits     = 0;  // significant bits
  bool little   = true;
  bool isSigned = true;

  bool init(snd_pcm_format_t fmt)
  {
    if (!snd_pcm_format_linear(fmt) || snd_pcm_format_float(fmt))
      return false;
    bits     = snd_pcm_format_width(fmt);
    int phys = snd_pcm_format_physical_width(fmt);
    if (bits <= 0 || bits > 32 || phys <= 0 || phys % 8 != 0)
      return false;
    bytes    = phys / 8;
    little   = snd_pcm_format_little_endian(fmt) == 1 || bytes == 1;
    isSigned = snd_pcm_format_signed(fmt) == 1;
    return true;
  }

  inline int64_t decode(const uint8_t* p) const
  {
    uint64_t raw = 0;
    if (little)
      for (int i = bytes - 1; i >= 0; --i)
        raw = (raw << 8) | p[i];
    else
      for (int i = 0; i < bytes; ++i)
        raw = (raw << 8) | p[i];

    // Keep only the significant bits (e.g. S24_LE lives in the low 24 bits of 32).
    const uint64_t mask = (bits == 64) ? ~0ULL : ((1ULL << bits) - 1);
    raw &= mask;

    if (isSigned)
    {
      const uint64_t signBit = 1ULL << (bits - 1);
      return static_cast<int64_t>(raw ^ signBit) - static_cast<int64_t>(signBit);
    }
    return static_cast<int64_t>(raw) - (int64_t(1) << (bits - 1));
  }

  double fullScale() const
  {
    return static_cast<double>(int64_t(1) << (bits - 1));
  }
};

// Engineering notation (exponent a multiple of 3), 2 significant digits,
// leading sign, fixed width: e.g. "+1.2e-06", " -12e-09", "+120e-09".
static std::string engineering(double v)
{
  char out[32];
  if (v == 0.0 || !std::isfinite(v))
  {
    std::snprintf(out, sizeof(out), "%+4.1fe+00", v);
    return out;
  }
  const char sign = v < 0 ? '-' : '+';
  double     a    = std::fabs(v);

  // round to 2 significant digits first, so 9.96e-7 becomes 1.0e-6 (not 10e-7)
  int e = static_cast<int>(std::floor(std::log10(a)));
  a     = std::round(a / std::pow(10.0, e - 1)) * std::pow(10.0, e - 1);
  e     = static_cast<int>(std::floor(std::log10(a) + 1e-9));

  const int    e3 = static_cast<int>(std::floor(e / 3.0)) * 3;
  const double m  = a / std::pow(10.0, e3);  // 1.0 .. 990
  char         mant[16];
  if (e - e3 == 0)
    std::snprintf(mant, sizeof(mant), "%c%.1f", sign, m);
  else
    std::snprintf(mant, sizeof(mant), "%c%.0f", sign, m);
  std::snprintf(out, sizeof(out), "%4se%+03d", mant, e3);
  return out;
}

static const char* channelLabel(size_t ch)
{
  static char buf[32];
  switch (ch)
  {
    case 0:
      return "ch1 (L)";
    case 1:
      return "ch2 (R)";
    default:
      std::snprintf(buf, sizeof(buf), "ch%zu", ch + 1);
      return buf;
  }
}

// Prints a heading plus one line per channel. On a terminal the previous block
// is overwritten in place (cursor moved up), otherwise blocks are appended.
// voltsPeak > 0 adds DC in mV and RMS in µV columns (full scale = voltsPeak).
static void report(const std::vector<ChannelStats>& stats, double fullScale, double voltsPeak)
{
  // RMS of a full-scale sine is fullScale / sqrt(2), so add 20*log10(sqrt(2)) = +3.01 dB
  static const double sineRef = 20.0 * std::log10(std::sqrt(2.0));

  if (g_isTty && g_blockShown)
    std::printf("\033[%zuA", stats.size() + 1);
  std::printf("\r%-8s %9s", "", "DC");
  if (voltsPeak > 0.0)
    std::printf(" %11s", "DC mV");
  std::printf(" %9s %9s", "DC dBFS", "RMS dBFS");
  if (voltsPeak > 0.0)
    std::printf(" %12s", "RMS µV");  // 'µ' is 2 bytes in UTF-8: width 12 shows as 11
  std::printf("\n");
  for (size_t ch = 0; ch < stats.size(); ++ch)
  {
    const double dc    = stats[ch].dc / fullScale;
    const double rms   = std::sqrt(std::max(0.0, stats[ch].meanSq)) / fullScale;
    const double dcDb  = 20.0 * std::log10(std::fabs(dc));  // -inf for exactly 0
    const double rmsDb = 20.0 * std::log10(rms) + sineRef;
    std::printf("%-8s %9s", channelLabel(ch), engineering(dc).c_str());
    if (voltsPeak > 0.0)
      std::printf(" %+11.4f", dc * voltsPeak * 1000.0);
    std::printf(" %9.1f %9.1f", dcDb, rmsDb);
    if (voltsPeak > 0.0)
      std::printf(" %11.3f", rms * voltsPeak * 1e6);  // true RMS voltage, not sine-referenced
    std::printf("\n");
  }
  std::fflush(stdout);
  g_blockShown = true;
}

int main(int argc, char** argv)
{
  std::string device     = "default";
  long        intervalMs = 100;
  long        rate       = 48000;
  long        channels   = 2;
  std::string formatName = "S32_LE";
  long        discard    = 50000;
  double      cutoffHz   = 1.0;
  double      voltsPeak  = 0.0;  // 0 = not given

  static const option longOpts[] = {
    { "help", no_argument, nullptr, 'H' },
    { nullptr, 0, nullptr, 0 },
  };

  int opt;
  while ((opt = getopt_long(argc, argv, "h:t:s:f:c:d:l:V:", longOpts, nullptr)) != -1)
  {
    switch (opt)
    {
      case 'h':
        device = optarg;
        break;
      case 't':
        if (!parseLong(optarg, intervalMs) || intervalMs <= 0)
        {
          std::fprintf(stderr, "invalid interval: %s\n", optarg);
          return 1;
        }
        break;
      case 's':
        if (!parseLong(optarg, rate) || rate <= 0)
        {
          std::fprintf(stderr, "invalid sample rate: %s\n", optarg);
          return 1;
        }
        break;
      case 'c':
        if (!parseLong(optarg, channels) || channels <= 0)
        {
          std::fprintf(stderr, "invalid channel count: %s\n", optarg);
          return 1;
        }
        break;
      case 'd':
        if (!parseLong(optarg, discard) || discard < 0)
        {
          std::fprintf(stderr, "invalid discard count: %s\n", optarg);
          return 1;
        }
        break;
      case 'V':
        if (!parseDouble(optarg, voltsPeak) || !(voltsPeak > 0.0))
        {
          std::fprintf(stderr, "invalid peak voltage: %s\n", optarg);
          return 1;
        }
        break;
      case 'l':
        if (!parseDouble(optarg, cutoffHz) || !(cutoffHz > 0.0))
        {
          std::fprintf(stderr, "invalid crossover frequency: %s\n", optarg);
          return 1;
        }
        break;
      case 'f':
        formatName = optarg;
        break;
      case 'H':
        usage(argv[0]);
        return 0;
      default:
        usage(argv[0]);
        return 1;
    }
  }
  if (optind < argc)
  {
    usage(argv[0]);
    return 1;
  }

  const snd_pcm_format_t format = snd_pcm_format_value(formatName.c_str());
  SampleDecoder          decoder;
  if (format == SND_PCM_FORMAT_UNKNOWN || !decoder.init(format))
  {
    std::fprintf(stderr, "unsupported sample format: %s (need a linear integer format, e.g. S32_LE)\n",
                 formatName.c_str());
    return 1;
  }

  // --- open and configure the capture device -----------------------------
  snd_pcm_t* pcm = nullptr;
  int        err = snd_pcm_open(&pcm, device.c_str(), SND_PCM_STREAM_CAPTURE, 0);
  if (err < 0)
  {
    std::fprintf(stderr, "cannot open '%s': %s\n", device.c_str(), snd_strerror(err));
    return 1;
  }

  snd_pcm_hw_params_t* hw;
  snd_pcm_hw_params_alloca(&hw);
  unsigned int      actualRate   = static_cast<unsigned int>(rate);
  snd_pcm_uframes_t bufferFrames = 0;
  if ((err = snd_pcm_hw_params_any(pcm, hw)) < 0 || (err = snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED)) < 0 || (err = snd_pcm_hw_params_set_format(pcm, hw, format)) < 0 || (err = snd_pcm_hw_params_set_channels(pcm, hw, static_cast<unsigned int>(channels))) < 0 || (err = snd_pcm_hw_params_set_rate_near(pcm, hw, &actualRate, nullptr)) < 0)
  {
    std::fprintf(stderr, "cannot configure '%s' (%s, %ld ch, %ld Hz): %s\n", device.c_str(),
                 formatName.c_str(), channels, rate, snd_strerror(err));
    snd_pcm_close(pcm);
    return 1;
  }
  // ~0.5 s of buffer gives plenty of headroom against overruns.
  unsigned int bufferTimeUs = 500000;
  snd_pcm_hw_params_set_buffer_time_near(pcm, hw, &bufferTimeUs, nullptr);
  if ((err = snd_pcm_hw_params(pcm, hw)) < 0)
  {
    std::fprintf(stderr, "cannot apply hw params: %s\n", snd_strerror(err));
    snd_pcm_close(pcm);
    return 1;
  }
  snd_pcm_hw_params_get_buffer_size(hw, &bufferFrames);
  if (cutoffHz >= actualRate / 2.0)
  {
    std::fprintf(stderr, "crossover %g Hz must be below half the sample rate (%u Hz)\n", cutoffHz, actualRate);
    snd_pcm_close(pcm);
    return 1;
  }
  if (actualRate != static_cast<unsigned int>(rate))
    std::fprintf(stderr, "note: requested %ld Hz, device runs at %u Hz\n", rate, actualRate);

  // --- signal handling: no SA_RESTART so blocking reads return -EINTR ------
  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_handler = onSignal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);

  std::fprintf(stderr, "capturing from '%s': %s, %ld ch, %u Hz, discarding first %ld frames, LR2 crossover %g Hz, report every %ld ms (Ctrl-C to stop)\n",
               device.c_str(), formatName.c_str(), channels, actualRate, discard, cutoffHz, intervalMs);

  g_isTty = isatty(STDOUT_FILENO);

  // Report interval measured in frames, so reports are exact w.r.t. the audio clock.
  const uint64_t            reportFrames = std::max<uint64_t>(1, static_cast<uint64_t>(actualRate) * static_cast<uint64_t>(intervalMs) / 1000);
  const size_t              chunkFrames  = std::max<size_t>(64, std::min<size_t>(bufferFrames / 4, 4096));
  const size_t              frameBytes   = static_cast<size_t>(decoder.bytes) * static_cast<size_t>(channels);
  std::vector<uint8_t>      buf(chunkFrames * frameBytes);
  std::vector<ChannelStats> stats(static_cast<size_t>(channels));
  uint64_t                  discardLeft       = static_cast<uint64_t>(discard);
  uint64_t                  totalFrames       = 0;
  uint64_t                  framesSinceReport = 0;
  const double              fullScale         = decoder.fullScale();
  const Biquad              lpc               = Biquad::linkwitzRiley2(cutoffHz, actualRate, false);
  const Biquad              hpc               = Biquad::linkwitzRiley2(cutoffHz, actualRate, true);
  int                       rc                = 0;

  while (!g_stop)
  {
    // Never read past the end of the discard period or the next report boundary.
    const uint64_t    want = std::min<uint64_t>(chunkFrames, discardLeft ? discardLeft : reportFrames - framesSinceReport);
    snd_pcm_sframes_t n    = snd_pcm_readi(pcm, buf.data(), static_cast<snd_pcm_uframes_t>(want));
    if (n < 0)
    {
      if (n == -EINTR)
        continue;
      if (n == -EPIPE)
      {
        std::fprintf(stderr, "warning: overrun\n");
        g_blockShown = false;  // don't overwrite the warning
      }
      if (snd_pcm_recover(pcm, static_cast<int>(n), 1) < 0)
      {
        std::fprintf(stderr, "read error: %s\n", snd_strerror(static_cast<int>(n)));
        rc = 1;
        break;
      }
      continue;
    }

    // The filters run during the startup discard period too, so they have
    // settled by the time reporting begins.
    const bool     analyze = discardLeft == 0;
    const uint8_t* p       = buf.data();
    for (snd_pcm_sframes_t f = 0; f < n; ++f)
      for (long ch = 0; ch < channels; ++ch, p += decoder.bytes)
      {
        const int64_t v  = decoder.decode(p);
        ChannelStats& st = stats[static_cast<size_t>(ch)];
        st.process(lpc, hpc, v);
      }

    if (!analyze)
    {
      discardLeft -= std::min<uint64_t>(discardLeft, static_cast<uint64_t>(n));
      continue;
    }
    totalFrames += static_cast<uint64_t>(n);
    framesSinceReport += static_cast<uint64_t>(n);
    if (framesSinceReport >= reportFrames)
    {
      framesSinceReport = 0;
      report(stats, fullScale, voltsPeak);
    }
  }

  if (g_stop && totalFrames)
  {
    report(stats, fullScale, voltsPeak);
  }

  snd_pcm_close(pcm);
  return rc;
}
