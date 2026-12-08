// dcoffset-ctl: set the DC offset that the ALSA "dcoffset" plugin adds to the
// playback signal. Values are in full-scale units (1.0 = digital full scale).
//
//   dcoffset-ctl            interactive: '+'/'-' step, type a number + Enter
//   dcoffset-ctl 0.05       set the offset and exit
//   dcoffset-ctl -g         print the current offset and exit

#include "dcoffset_shm.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <getopt.h>
#include <poll.h>
#include <string>
#include <termios.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;

static void onSignal(int)
{
  g_stop = 1;
}

static void usage(const char* prog)
{
  std::fprintf(stderr,
               "Usage: %s [options] [offset]\n"
               "  offset        set this offset (full-scale units, -1..1) and exit\n"
               "  -n <name>     shared-memory block, matches 'name' in the plugin config (default: default)\n"
               "  -s <step>     step for '+' / '-'            (default: 0.001)\n"
               "  -V <volts>    DAC output at full scale (peak), to also show volts\n"
               "  -g            print the current offset and exit\n"
               "  --help        show this help\n"
               "\n"
               "Keys: '+' / '-'   offset +/- step\n"
               "      '*' / '/'   step x10 / step /10\n"
               "      0-9 .       type a value; while typing, '-' / '+' set its sign,\n"
               "                  Enter applies, Esc cancels, Backspace edits\n"
               "      'z'         offset 0\n"
               "      'q', Ctrl-C quit (the offset stays in effect)\n",
               prog);
}

static bool parseDouble(const char* s, double& out)
{
  char* end = nullptr;
  errno     = 0;
  out       = std::strtod(s, &end);
  return errno == 0 && end != s && *end == '\0' && std::isfinite(out);
}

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

static double clampOffset(double v)
{
  return std::clamp(v, -1.0, 1.0);
}

int main(int argc, char** argv)
{
  std::string name    = "default";
  double      step    = 0.001;
  double      volts   = 0.0;
  bool        getOnly = false;

  static const option longOpts[] = {
    { "help", no_argument, nullptr, 'H' },
    { nullptr, 0, nullptr, 0 },
  };

  int opt;
  while ((opt = getopt_long(argc, argv, "n:s:V:g", longOpts, nullptr)) != -1)
  {
    switch (opt)
    {
      case 'n':
        name = optarg;
        break;
      case 's':
        if (!parseDouble(optarg, step) || step <= 0.0)
        {
          std::fprintf(stderr, "invalid step: %s\n", optarg);
          return 1;
        }
        break;
      case 'V':
        if (!parseDouble(optarg, volts) || volts <= 0.0)
        {
          std::fprintf(stderr, "invalid full-scale voltage: %s\n", optarg);
          return 1;
        }
        break;
      case 'g':
        getOnly = true;
        break;
      case 'H':
        usage(argv[0]);
        return 0;
      default:
        usage(argv[0]);
        return 1;
    }
  }

  dcoffset_shm_t* shm = dcoffset_shm_open(name.c_str());
  if (!shm)
  {
    std::fprintf(stderr, "cannot map /dev/shm/alsa-dcoffset-%s: %s\n", name.c_str(), std::strerror(errno));
    return 1;
  }

  auto format = [&](double v)
  {
    char buf[128];
    int  n = std::snprintf(buf, sizeof(buf), "%+.6f FS (%+9.4f %%)", v, v * 100.0);
    if (v != 0.0)
      n += std::snprintf(buf + n, sizeof(buf) - n, "  %7.2f dBFS", 20.0 * std::log10(std::fabs(v)));
    else
      n += std::snprintf(buf + n, sizeof(buf) - n, "     -inf dBFS");
    if (volts > 0.0)
      std::snprintf(buf + n, sizeof(buf) - n, "  %+9.3f mV", v * volts * 1000.0);
    return std::string(buf);
  };

  if (getOnly)
  {
    std::printf("%s\n", format(dcoffset_shm_get(shm)).c_str());
    return 0;
  }

  if (optind < argc)
  {
    double v;
    if (optind + 1 != argc || !parseDouble(argv[optind], v))
    {
      usage(argv[0]);
      return 1;
    }
    dcoffset_shm_set(shm, static_cast<float>(clampOffset(v)));
    std::printf("%s\n", format(dcoffset_shm_get(shm)).c_str());
    return 0;
  }

  std::signal(SIGINT, onSignal);
  std::signal(SIGTERM, onSignal);

  RawTerminal term;
  if (!term.active)
  {
    std::fprintf(stderr, "stdin is not a terminal; pass the offset as an argument instead\n");
    return 1;
  }

  std::fprintf(stderr, "'+'/'-' step, '*'/'/' step size, type a number + Enter, 'z' zero, 'q' quit\n");

  std::string entry;
  bool        editing    = false;
  bool        negative   = false;
  uint32_t    lastFrames = __atomic_load_n(&shm->frames, __ATOMIC_RELAXED);
  bool        playing    = false;

  auto redraw = [&]()
  {
    double v = dcoffset_shm_get(shm);
    std::printf("\r\033[K%s  step %g  [%s]", format(v).c_str(), step, playing ? "playing" : "idle");
    if (editing)
      std::printf("   new value: %s%s_", negative ? "-" : "", entry.c_str());
    std::fflush(stdout);
  };

  redraw();
  while (!g_stop)
  {
    pollfd pfd { STDIN_FILENO, POLLIN, 0 };
    int    r       = poll(&pfd, 1, 250);
    bool   changed = false;

    uint32_t frames     = __atomic_load_n(&shm->frames, __ATOMIC_RELAXED);
    bool     nowPlaying = frames != lastFrames;
    lastFrames          = frames;
    if (nowPlaying != playing)
    {
      playing = nowPlaying;
      changed = true;
    }

    if (r > 0 && (pfd.revents & POLLIN))
    {
      char    keys[64];
      ssize_t n = read(STDIN_FILENO, keys, sizeof(keys));
      for (ssize_t i = 0; i < n; i++)
      {
        char   c = keys[i];
        double v = dcoffset_shm_get(shm);
        changed  = true;

        if (editing)
        {
          if ((c >= '0' && c <= '9') || (c == '.' && entry.find('.') == std::string::npos))
            entry += c;
          else if (c == '-')
            negative = true;
          else if (c == '+')
            negative = false;
          else if (c == 127 || c == '\b')
          {
            if (!entry.empty())
              entry.pop_back();
            else
              editing = false;
          }
          else if (c == '\n' || c == '\r')
          {
            double parsed;
            if (parseDouble(entry.c_str(), parsed))
              dcoffset_shm_set(shm, static_cast<float>(clampOffset(negative ? -parsed : parsed)));
            editing = false;
          }
          else if (c == 27)  // Esc (an arrow key's escape sequence also cancels)
            editing = false;
          continue;
        }

        if ((c >= '0' && c <= '9') || c == '.')
        {
          editing  = true;
          negative = false;
          entry.assign(1, c);
        }
        else if (c == '+' || c == '=')
          dcoffset_shm_set(shm, static_cast<float>(clampOffset(v + step)));
        else if (c == '-' || c == '_')
          dcoffset_shm_set(shm, static_cast<float>(clampOffset(v - step)));
        else if (c == '*')
          step = std::min(step * 10.0, 1.0);
        else if (c == '/')
          step = std::max(step / 10.0, 1e-7);
        else if (c == 'z' || c == 'Z')
          dcoffset_shm_set(shm, 0.0f);
        else if (c == 'q' || c == 'Q')
          g_stop = 1;
      }
    }

    if (changed)
      redraw();
  }

  std::printf("\n");
  dcoffset_shm_close(shm);
  return 0;
}
