// adc2dac: copy audio from an ALSA capture device to an ALSA playback device,
// applying an adjustable gain. '+' / '-' raise / lower the gain by sqrt(2)
// (3 dB); Ctrl-C stops. Samples are transported as S32_LE (use plughw: devices
// if the hardware wants another format).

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
#include <poll.h>
#include <string>
#include <termios.h>
#include <unistd.h>
#include <vector>

static volatile sig_atomic_t g_stop = 0;

static void onSignal(int)
{
  g_stop = 1;
}

static void usage(const char* prog)
{
  std::fprintf(stderr,
               "Usage: %s [options] <source> <sink>\n"
               "  <source>      ALSA capture device,  e.g. plughw:2,1\n"
               "  <sink>        ALSA playback device, e.g. plughw:2,0\n"
               "  -s <rate>     sample rate in Hz      (default: 48000)\n"
               "  -c <n>        number of channels     (default: 2)\n"
               "  --help        show this help\n"
               "\n"
               "Keys: '+' gain * sqrt(2) (+3 dB), '-' gain / sqrt(2) (-3 dB), Ctrl-C quits.\n",
               prog);
}

static bool parseLong(const char* s, long& out)
{
  char* end = nullptr;
  errno     = 0;
  out       = std::strtol(s, &end, 10);
  return errno == 0 && end != s && *end == '\0';
}

// Puts the terminal into non-canonical, no-echo mode (keeping ISIG so Ctrl-C
// still raises SIGINT) and restores it on destruction.
struct RawTerminal
{
  bool    active = false;
  termios saved {};

  RawTerminal()
  {
    if (!isatty(STDIN_FILENO) || tcgetattr(STDIN_FILENO, &saved) != 0)
      return;
    termios raw = saved;
    raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
    raw.c_cc[VMIN]  = 0;
    raw.c_cc[VTIME] = 0;
    active          = tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
  }

  ~RawTerminal()
  {
    if (active)
      tcsetattr(STDIN_FILENO, TCSANOW, &saved);
  }
};

static bool configure(snd_pcm_t* pcm, const char* name, unsigned int& rate, unsigned int channels,
                      snd_pcm_uframes_t& period, snd_pcm_uframes_t& buffer)
{
  snd_pcm_hw_params_t* hw;
  snd_pcm_hw_params_alloca(&hw);
  int err;
  if ((err = snd_pcm_hw_params_any(pcm, hw)) < 0 || (err = snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED)) < 0 || (err = snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_S32_LE)) < 0 || (err = snd_pcm_hw_params_set_channels(pcm, hw, channels)) < 0 || (err = snd_pcm_hw_params_set_rate_near(pcm, hw, &rate, nullptr)) < 0 || (err = snd_pcm_hw_params_set_period_size_near(pcm, hw, &period, nullptr)) < 0 || (err = snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buffer)) < 0 || (err = snd_pcm_hw_params(pcm, hw)) < 0)
  {
    std::fprintf(stderr, "cannot configure '%s' (S32_LE, %u ch, %u Hz): %s\n", name, channels, rate,
                 snd_strerror(err));
    return false;
  }
  snd_pcm_hw_params_get_period_size(hw, &period, nullptr);
  snd_pcm_hw_params_get_buffer_size(hw, &buffer);
  return true;
}

// Fills the playback buffer with 'frames' of silence, giving the capture side
// time to deliver before the DAC runs dry.
static int prefill(snd_pcm_t* pcm, unsigned int channels, snd_pcm_uframes_t frames)
{
  std::vector<int32_t> zeros(frames * channels, 0);
  snd_pcm_sframes_t    n = snd_pcm_writei(pcm, zeros.data(), frames);
  return n < 0 ? static_cast<int>(n) : 0;
}

static void reportGain(int steps)
{
  const double gain = std::pow(2.0, steps / 2.0);
  std::printf("\rgain %8.4f  (%+5.1f dB)  ", gain, 20.0 * std::log10(gain));
  std::fflush(stdout);
}

int main(int argc, char** argv)
{
  long rate     = 48000;
  long channels = 2;

  static const option longOpts[] = {
    { "help", no_argument, nullptr, 'H' },
    { nullptr, 0, nullptr, 0 },
  };

  int opt;
  while ((opt = getopt_long(argc, argv, "s:c:", longOpts, nullptr)) != -1)
  {
    switch (opt)
    {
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
      case 'H':
        usage(argv[0]);
        return 0;
      default:
        usage(argv[0]);
        return 1;
    }
  }
  if (argc - optind != 2)
  {
    usage(argv[0]);
    return 1;
  }
  const char*        source = argv[optind];
  const char*        sink   = argv[optind + 1];
  const unsigned int nch    = static_cast<unsigned int>(channels);

  // --- open and configure both devices -----------------------------------
  snd_pcm_t* cap  = nullptr;
  snd_pcm_t* play = nullptr;
  int        err;
  if ((err = snd_pcm_open(&cap, source, SND_PCM_STREAM_CAPTURE, 0)) < 0)
  {
    std::fprintf(stderr, "cannot open source '%s': %s\n", source, snd_strerror(err));
    return 1;
  }
  if ((err = snd_pcm_open(&play, sink, SND_PCM_STREAM_PLAYBACK, 0)) < 0)
  {
    std::fprintf(stderr, "cannot open sink '%s': %s\n", sink, snd_strerror(err));
    snd_pcm_close(cap);
    return 1;
  }

  unsigned int      capRate = static_cast<unsigned int>(rate), playRate = capRate;
  snd_pcm_uframes_t capPeriod = 512, capBuffer = 4096;
  snd_pcm_uframes_t playPeriod = 512, playBuffer = 4096;
  if (!configure(cap, source, capRate, nch, capPeriod, capBuffer) || !configure(play, sink, playRate, nch, playPeriod, playBuffer))
  {
    snd_pcm_close(cap);
    snd_pcm_close(play);
    return 1;
  }
  if (capRate != playRate)
  {
    std::fprintf(stderr, "rate mismatch: source runs at %u Hz, sink at %u Hz\n", capRate, playRate);
    snd_pcm_close(cap);
    snd_pcm_close(play);
    return 1;
  }
  if (capRate != static_cast<unsigned int>(rate))
    std::fprintf(stderr, "note: requested %ld Hz, devices run at %u Hz\n", rate, capRate);

  // --- signal handling: no SA_RESTART so blocking reads return -EINTR ------
  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_handler = onSignal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);

  std::fprintf(stderr, "'%s' -> '%s': %ld ch, %u Hz, period %lu frames ('+'/'-' gain, Ctrl-C to stop)\n",
               source, sink, channels, capRate, static_cast<unsigned long>(capPeriod));

  RawTerminal term;

  const snd_pcm_uframes_t chunk = capPeriod;
  const snd_pcm_uframes_t fill  = std::min<snd_pcm_uframes_t>(2 * chunk, playBuffer);
  std::vector<int32_t>    buf(chunk * nch);
  int                     gainSteps = 0;  // gain = sqrt(2)^gainSteps
  double                  gain      = 1.0;
  int                     rc        = 0;

  prefill(play, nch, fill);
  snd_pcm_start(cap);
  reportGain(gainSteps);

  while (!g_stop)
  {
    // --- keyboard ----------------------------------------------------------
    pollfd pfd { STDIN_FILENO, POLLIN, 0 };
    if (term.active && poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN))
    {
      char    keys[16];
      ssize_t k = read(STDIN_FILENO, keys, sizeof(keys));
      for (ssize_t i = 0; i < k; ++i)
      {
        if (keys[i] == '+' || keys[i] == '=')
          ++gainSteps;
        else if (keys[i] == '-' || keys[i] == '_')
          --gainSteps;
        else
          continue;
        gain = std::pow(2.0, gainSteps / 2.0);
        reportGain(gainSteps);
      }
    }

    // --- capture -----------------------------------------------------------
    snd_pcm_sframes_t n = snd_pcm_readi(cap, buf.data(), chunk);
    if (n < 0)
    {
      if (n == -EINTR)
        continue;
      if (n == -EPIPE)
        std::fprintf(stderr, "\nwarning: overrun\n");
      if (snd_pcm_recover(cap, static_cast<int>(n), 1) < 0)
      {
        std::fprintf(stderr, "\nread error: %s\n", snd_strerror(static_cast<int>(n)));
        rc = 1;
        break;
      }
      reportGain(gainSteps);
      continue;
    }

    // --- gain with saturation ---------------------------------------------
    if (gainSteps != 0)
      for (size_t i = 0, e = static_cast<size_t>(n) * nch; i < e; ++i)
      {
        const double v = std::round(buf[i] * gain);
        buf[i]         = static_cast<int32_t>(std::clamp(v, -2147483648.0, 2147483647.0));
      }

    // --- playback ----------------------------------------------------------
    const int32_t*    p    = buf.data();
    snd_pcm_uframes_t left = static_cast<snd_pcm_uframes_t>(n);
    while (left > 0 && !g_stop)
    {
      snd_pcm_sframes_t w = snd_pcm_writei(play, p, left);
      if (w < 0)
      {
        if (w == -EINTR)
          continue;
        if (w == -EPIPE)
          std::fprintf(stderr, "\nwarning: underrun\n");
        if (snd_pcm_recover(play, static_cast<int>(w), 1) < 0)
        {
          std::fprintf(stderr, "\nwrite error: %s\n", snd_strerror(static_cast<int>(w)));
          rc     = 1;
          g_stop = 1;
          break;
        }
        prefill(play, nch, fill);
        reportGain(gainSteps);
        continue;
      }
      p += static_cast<size_t>(w) * nch;
      left -= static_cast<snd_pcm_uframes_t>(w);
    }
  }

  std::printf("\n");
  snd_pcm_drop(play);
  snd_pcm_close(cap);
  snd_pcm_close(play);
  return rc;
}
