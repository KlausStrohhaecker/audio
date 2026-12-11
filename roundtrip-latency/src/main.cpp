// roundtrip-latency: measure the total latency of an audio codec whose analog
// output is wired back to its analog input (analog loopback). Capture and
// playback are started once and then run continuously in the loop a
// full-duplex application runs: read one period, write the same number of
// frames. Every measurement injects a pseudo-random noise burst at a known
// playback stream position (on every output channel) and finds it in the
// capture stream by cross-correlation (FFT, with sub-sample parabolic
// interpolation). Both streams count frames from the start trigger, so
//   codec latency = capture position - playback position
// is the codec's own round trip: DAC interface FIFO, DAC interpolation filter,
// analog path, ADC decimation filter and ADC interface FIFO.
//
// The streams are linked (snd_pcm_link) so they share one start trigger. If
// that is not possible they are started back to back and the difference of
// their kernel trigger timestamps is used as a correction.
//
// The streams are NEVER stopped and restarted while the tool runs, and an XRUN
// does not stop them either: stop_threshold is the boundary, playback fills
// played-out space with silence, and after an XRUN the lost frames are skipped
// with snd_pcm_forward(). Measurement windows that overlap an XRUN are
// discarded. On the Raspberry
// Pi 5 (RP1, dw-axi-dmac) restarting a linked capture+playback pair corrupts
// the DMA driver and crashes the kernel:
// https://github.com/raspberrypi/linux/issues/7320
// For the same reason the streams are unlinked before they are stopped.
//
// The playback buffer is kept full (like JACK does), so every written frame
// waits one full buffer before it is played. Besides the codec latency the tool
// therefore reports the round trip as the application sees it: from the
// snd_pcm_writei() that hands the burst's first frame to ALSA until the
// snd_pcm_readi() that returns it, counted in capture frames. That is
//   playback buffer + codec latency + wait until the capture period is complete
// (minus the one period the loop reads before it writes), so it depends on -p
// and -b.
//
// Samples are transported as S32_LE (use plughw: devices if the hardware wants
// another format; keep the rate equal to the hardware rate so no resampler adds
// delay).

#include <alsa/asoundlib.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <complex>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <getopt.h>
#include <limits>
#include <sched.h>
#include <sys/mman.h>
#include <string>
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
               "  -s <rate>     sample rate in Hz                       (default: 48000)\n"
               "  -c <n>        number of channels                      (default: 2)\n"
               "  -n <runs>     number of measurements, 1 .. 100        (default: 5)\n"
               "  -a <dBFS>     peak level of the noise burst           (default: -12)\n"
               "  -L <frames>   length of the noise burst               (default: 8192)\n"
               "  -m <ms>       largest latency searched for            (default: 500)\n"
               "  -p <frames>   ALSA period size                        (default: 512)\n"
               "  -b <frames>   ALSA buffer size                        (default: 4096)\n"
               "  -O            optimize: find the smallest period / buffer that runs\n"
               "                without XRUNs (tries period 16 .. b/2 with buffer = 2, 3\n"
               "                or 4 periods, smallest buffer first; -b is the largest\n"
               "                buffer tried; -n defaults to 10 and -m to 20 here)\n"
               "  -t <trials>   optimize: trials a setting must pass in a row (default: 3)\n"
               "  -W <seconds>  probe: run the duplex loop with silence and poll both ALSA\n"
               "                pointers as fast as possible (keeps one CPU core busy);\n"
               "                reports how many frames each pointer update delivers\n"
               "                (capture) or consumes (playback) and how often updates come\n"
               "  --help        show this help\n"
               "\n"
               "Wire the codec's analog output to its analog input. The noise burst is played\n"
               "on all output channels; every input channel is analyzed separately. The\n"
               "tool runs the read-period / write-period loop of a full-duplex application\n"
               "with the playback buffer kept full, and reports two latencies:\n"
               "  codec       the codec's own round trip (DAC + analog + ADC), no buffering\n"
               "  user        what the application sees: from the snd_pcm_writei() that\n"
               "              hands over a frame until the snd_pcm_readi() that returns it\n"
               "              (buffer - period queued before it + codec + rest of the\n"
               "              capture period it lands in)\n"
               "'gain' is the loop gain from output to input. 'quality' is the correlation\n"
               "peak over the RMS of the rest of the correlation; below 20 dB the result is\n"
               "not trusted. The tool tries SCHED_FIFO scheduling (needs an rtprio limit).\n"
               "\n"
               "How the codec latency leaves out ALSA buffering: both streams count frames\n"
               "from their start trigger. The burst starts at playback position W and is\n"
               "found at capture position C, so\n"
               "  codec = (C - W) + (capture start - playback start) * rate\n"
               "(the start difference comes from the kernel trigger timestamps; it is 0 for\n"
               "linked streams). Frame W leaves the playback ring buffer W frames after the\n"
               "start however long it waited there, so buffer and period sizes drop out.\n"
               "What remains is everything between the two ring buffers: DMA and I2S FIFOs,\n"
               "DAC interpolation filter, analog path, ADC decimation filter. The trigger\n"
               "timestamp is not the exact moment the hardware starts moving frames, so the\n"
               "value is good to about +-1..2 frames; it stays fixed within one call.\n"
               "\n"
               "USB interfaces: snd-usb-audio advances the stream position when USB transfers\n"
               "complete, not when samples reach the converter. With a USB device the codec\n"
               "value therefore also contains the in-flight USB transfers, the bus transport\n"
               "and the device's internal buffering, which cannot be told apart, and its\n"
               "start alignment is less precise. The user value is correct either way. (On\n"
               "an I2S codec such as the Raspberry Pi 5 + ess HAT there is no USB in the\n"
               "path.)\n"
               "\n"
               "The streams are started once and never stopped or restarted until the end,\n"
               "not even on an XRUN (on the Raspberry Pi 5, restarting the streams can crash\n"
               "the kernel, see https://github.com/raspberrypi/linux/issues/7320). Frames lost\n"
               "in an XRUN are skipped and windows that overlap one are discarded. XRUNs\n"
               "in the first 0.5 s (startup) are reported separately and ignored.\n"
               "\n"
               "Exit status: 0 all good, 2 XRUNs occurred, 1 error (with -O: 0 a setting\n"
               "was found, 1 none or an error).\n",
               prog);
}

static bool parseLong(const char* s, long& out)
{
  char* end = nullptr;
  errno     = 0;
  out       = std::strtol(s, &end, 10);
  return errno == 0 && end != s && *end == '\0';
}

static bool parseDouble(const char* s, double& out)
{
  char* end = nullptr;
  errno     = 0;
  out       = std::strtod(s, &end);
  return errno == 0 && end != s && *end == '\0';
}

// ---------------------------------------------------------------------------
// FFT: in-place iterative radix-2, size must be a power of two.

using cplx = std::complex<double>;

static void fft(std::vector<cplx>& a, bool inverse)
{
  const size_t n = a.size();
  for (size_t i = 1, j = 0; i < n; ++i)
  {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1)
      j ^= bit;
    j ^= bit;
    if (i < j)
      std::swap(a[i], a[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1)
  {
    const double ang = 2.0 * M_PI / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
    const cplx   wl(std::cos(ang), std::sin(ang));
    for (size_t i = 0; i < n; i += len)
    {
      cplx w(1.0, 0.0);
      for (size_t k = 0; k < len / 2; ++k)
      {
        const cplx u       = a[i + k];
        const cplx v       = a[i + k + len / 2] * w;
        a[i + k]           = u + v;
        a[i + k + len / 2] = u - v;
        w *= wl;
      }
    }
  }
  if (inverse)
    for (auto& x : a)
      x /= static_cast<double>(n);
}

static size_t nextPow2(size_t n)
{
  size_t p = 1;
  while (p < n)
    p <<= 1;
  return p;
}

// ---------------------------------------------------------------------------
// ALSA setup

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

  // Never start on a write or read: both streams are started explicitly. Never
  // stop on an XRUN either (see the header comment).
  snd_pcm_sw_params_t* sw;
  snd_pcm_sw_params_alloca(&sw);
  snd_pcm_uframes_t boundary = 0;
  if ((err = snd_pcm_sw_params_current(pcm, sw)) < 0 || (err = snd_pcm_sw_params_get_boundary(sw, &boundary)) < 0 || (err = snd_pcm_sw_params_set_start_threshold(pcm, sw, boundary)) < 0 || (err = snd_pcm_sw_params_set_stop_threshold(pcm, sw, boundary)) < 0 || (err = snd_pcm_sw_params_set_avail_min(pcm, sw, period)) < 0 || (err = snd_pcm_sw_params_set_tstamp_mode(pcm, sw, SND_PCM_TSTAMP_ENABLE)) < 0 || (err = snd_pcm_sw_params_set_tstamp_type(pcm, sw, SND_PCM_TSTAMP_TYPE_MONOTONIC)) < 0 || (err = snd_pcm_sw_params(pcm, sw)) < 0)
  {
    std::fprintf(stderr, "cannot set sw params of '%s': %s\n", name, snd_strerror(err));
    return false;
  }
  // Keep running through XRUNs: playback overwrites what was played with
  // silence, so an underrun plays silence instead of stale data.
  if (snd_pcm_stream(pcm) == SND_PCM_STREAM_PLAYBACK && ((err = snd_pcm_sw_params_set_silence_threshold(pcm, sw, 0)) < 0 || (err = snd_pcm_sw_params_set_silence_size(pcm, sw, boundary)) < 0 || (err = snd_pcm_sw_params(pcm, sw)) < 0))
  {
    std::fprintf(stderr, "cannot set silence params of '%s': %s\n", name, snd_strerror(err));
    return false;
  }
  return true;
}

static bool triggerTime(snd_pcm_t* pcm, double& seconds)
{
  snd_pcm_status_t* st;
  snd_pcm_status_alloca(&st);
  if (snd_pcm_status(pcm, st) < 0)
    return false;
  snd_htimestamp_t ts;
  snd_pcm_status_get_trigger_htstamp(st, &ts);
  seconds = static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
  return true;
}

// ---------------------------------------------------------------------------
// One measurement

struct ChannelResult
{
  double pos      = 0;      // capture frame where the burst starts (sub-sample)
  double quality  = 0;      // dB, correlation peak over correlation RMS elsewhere
  double gain     = 0;      // dB, loop gain estimated from the correlation peak
  bool   inverted = false;  // the loop inverts the signal
  bool   clipped  = false;
};

struct Setup
{
  snd_pcm_t*           cap    = nullptr;
  snd_pcm_t*           play   = nullptr;
  unsigned int         nch    = 2;
  unsigned int         rate   = 48000;
  snd_pcm_uframes_t    period = 512, playPeriod = 512, playBuffer = 4096, capBuffer = 4096;
  bool                 linked  = false;
  size_t               prefill = 0;  // playback queue depth after each write (= buffer size)
  size_t               lead    = 0;  // silent frames in a window before the burst is written
  size_t               capLen  = 0;  // frames per measurement window
  size_t               settle  = 0;  // frames before the first window
  size_t               runs    = 0;
  std::vector<double>  burst;           // noise burst, -1 .. +1 scaled to the level
  std::vector<int32_t> burstInt;        // the same as S32 samples
  std::vector<size_t>  burstWrittenAt;  // per window: frames read when its burst start was written
  std::vector<size_t>  readEnds;        // frames read after each snd_pcm_readi()
  std::vector<size_t>  xrunsAt;         // frames read when an XRUN was found
  size_t               overruns = 0, overrunFrames = 0, underruns = 0, underrunFrames = 0;
  bool                 stopOnXrun   = false;  // optimizer: end the series at the first XRUN
  size_t               startupXruns = 0;      // XRUNs before the first window (not counted above)

  // A window is valid if no XRUN happened from before its first written frame
  // until its last captured frame.
  bool windowValid(size_t i) const
  {
    const size_t from = winStart(i) > prefill + period ? winStart(i) - prefill - period : 0;
    const size_t to   = winStart(i) + capLen + period;
    for (size_t g : xrunsAt)
      if (g >= from && g <= to)
        return false;
    return true;
  }

  // Window i covers capture frames [winStart(i), winStart(i) + capLen). Its
  // burst starts at playback position winStart(i) + lead + prefill.
  size_t winStart(size_t i) const
  {
    return settle + i * capLen;
  }
  size_t burstPlayPos(size_t i) const
  {
    return winStart(i) + lead + prefill;
  }

  int32_t playSample(size_t pos) const
  {
    const size_t first = burstPlayPos(0);
    if (pos < first)
      return 0;
    const size_t i = (pos - first) / capLen;
    const size_t o = (pos - first) % capLen;
    return i < runs && o < burstInt.size() ? burstInt[o] : 0;
  }
};

// Stops both streams: unlink first (see the header comment), then drop.
static void stopStreams(Setup& s)
{
  if (s.linked)
  {
    snd_pcm_unlink(s.cap);
    s.linked = false;
  }
  snd_pcm_drop(s.play);
  snd_pcm_drop(s.cap);
}

static bool writeAll(Setup& s, const int32_t* data, size_t frames)
{
  while (frames > 0)
  {
    if (g_stop)
      return false;
    snd_pcm_sframes_t w = snd_pcm_writei(s.play, data, frames);
    if (w == -EINTR)
      continue;
    if (w < 0)
    {
      std::fprintf(stderr, "playback: %s ", snd_strerror(static_cast<int>(w)));
      return false;
    }
    data += static_cast<size_t>(w) * s.nch;
    frames -= static_cast<size_t>(w);
  }
  return true;
}

// Prepares both streams, queues 'prefill' frames of silence for playback and
// starts both streams (once; see the header comment).
static bool startStreams(Setup& s, double& triggerOffset)
{
  int err;
  if ((err = snd_pcm_prepare(s.play)) < 0 || (snd_pcm_state(s.cap) != SND_PCM_STATE_PREPARED && (err = snd_pcm_prepare(s.cap)) < 0))
  {
    std::fprintf(stderr, "cannot prepare: %s\n", snd_strerror(err));
    return false;
  }

  // Queue the silence that sets the playback queue depth.
  const std::vector<int32_t> silence(s.prefill * s.nch, 0);
  {
    snd_pcm_sframes_t w = snd_pcm_writei(s.play, silence.data(), s.prefill);
    if (w != static_cast<snd_pcm_sframes_t>(s.prefill))
    {
      std::fprintf(stderr, "prefill failed: %s\n", w < 0 ? snd_strerror(static_cast<int>(w)) : "short write");
      return false;
    }
  }

  if (s.linked)
    err = snd_pcm_start(s.play);
  else if ((err = snd_pcm_start(s.play)) >= 0)
    err = snd_pcm_start(s.cap);
  if (err < 0)
  {
    std::fprintf(stderr, "cannot start: %s\n", snd_strerror(err));
    return false;
  }
  double tPlay = 0, tCap = 0;
  if (!triggerTime(s.play, tPlay) || !triggerTime(s.cap, tCap))
  {
    std::fprintf(stderr, "cannot read trigger timestamps\n");
    return false;
  }
  triggerOffset = tCap - tPlay;
  return true;
}

// Starts both streams once and runs the read-period / write-period loop until
// all windows are captured. Never restarts the streams: an XRUN ends the
// series. Returns the number of complete windows; 'ok' is false on an error or
// Ctrl-C.
static size_t run(Setup& s, std::vector<std::vector<int32_t>>& windows, double& triggerOffset, bool& ok)
{
  const unsigned int nch = s.nch;
  ok                     = false;
  auto complete          = [&](size_t read)
  {
    return read > s.settle ? std::min(s.runs, (read - s.settle) / s.capLen) : 0;
  };

  if (!startStreams(s, triggerOffset))
    return 0;
  std::vector<int32_t> buf(std::max<size_t>(s.period, s.prefill) * nch, 0);

  windows.assign(s.runs, std::vector<int32_t>(s.capLen * nch, 0));
  s.burstWrittenAt.assign(s.runs, std::numeric_limits<size_t>::max());
  s.readEnds.clear();
  s.readEnds.reserve(s.winStart(s.runs) / s.period + 16);
  const size_t end     = s.winStart(s.runs);
  size_t       read    = 0;
  size_t       written = s.prefill;
  // A period normally arrives within one period time. Without I2S clocks (e.g.
  // the codec, which is clock master, is powered down) nothing ever arrives and
  // ALSA would only give up after about 10 s; give up much sooner instead.
  const int stallMs = std::max(200, static_cast<int>(4 * s.period * 1000 / s.rate));
  while (read < end)
  {
    if (g_stop)
      return complete(read);

    const int ready = snd_pcm_wait(s.cap, stallMs);
    if (ready == 0)
    {
      std::fprintf(stderr,
                   "no capture data for %d ms at frame %zu: are the I2S clocks running?\n"
                   "(if the codec is the clock master, check that it is powered and up)\n",
                   stallMs, read);
      return complete(read);
    }

    // Capture overrun: the stream keeps running and the oldest frames are
    // overwritten. Skip past them (plus one period the DMA may be writing).
    const snd_pcm_sframes_t capAvail = snd_pcm_avail(s.cap);
    if (capAvail < 0)
    {
      std::fprintf(stderr, "capture: %s at frame %zu\n", snd_strerror(static_cast<int>(capAvail)), read);
      return complete(read);
    }
    if (static_cast<snd_pcm_uframes_t>(capAvail) > s.capBuffer)
    {
      const snd_pcm_sframes_t f = snd_pcm_forward(s.cap, static_cast<snd_pcm_uframes_t>(capAvail) - s.capBuffer + s.period);
      if (f < 0)
      {
        std::fprintf(stderr, "capture forward: %s at frame %zu\n", snd_strerror(static_cast<int>(f)), read);
        return complete(read);
      }
      const bool startup = read < s.settle;
      read += static_cast<size_t>(f);  // those frames stay zero in their windows
      if (startup)
      {
        ++s.startupXruns;
        continue;
      }
      s.xrunsAt.push_back(read - static_cast<size_t>(f));
      ++s.overruns;
      s.overrunFrames += static_cast<size_t>(f);
      if (s.stopOnXrun)
      {
        ok = true;
        return complete(read);
      }
      continue;
    }

    snd_pcm_sframes_t n = snd_pcm_readi(s.cap, buf.data(), s.period);
    if (n == -EINTR)
      continue;
    if (n < 0)
    {
      std::fprintf(stderr, "capture: %s at frame %zu\n", snd_strerror(static_cast<int>(n)), read);
      return complete(read);
    }

    // File the frames into their measurement windows.
    for (size_t j = 0; j < static_cast<size_t>(n); ++j)
    {
      const size_t pos = read + j;
      if (pos < s.settle || pos >= end)
        continue;
      const size_t i = (pos - s.settle) / s.capLen;
      const size_t o = (pos - s.settle) % s.capLen;
      std::copy_n(buf.data() + j * nch, nch, windows[i].data() + o * nch);
    }
    read += static_cast<size_t>(n);
    s.readEnds.push_back(read);

    // Playback underrun: the hardware ran past the written data and played
    // silence. Skip the frames it already played so positions stay aligned.
    const snd_pcm_sframes_t playAvail = snd_pcm_avail(s.play);
    if (playAvail < 0)
    {
      std::fprintf(stderr, "playback: %s at capture frame %zu\n", snd_strerror(static_cast<int>(playAvail)), read);
      return complete(read);
    }
    if (static_cast<snd_pcm_uframes_t>(playAvail) > s.playBuffer)
    {
      const snd_pcm_sframes_t f = snd_pcm_forward(s.play, static_cast<snd_pcm_uframes_t>(playAvail) - s.playBuffer);
      if (f < 0)
      {
        std::fprintf(stderr, "playback forward: %s at capture frame %zu\n", snd_strerror(static_cast<int>(f)), read);
        return complete(read);
      }
      written += static_cast<size_t>(f);
      if (read < s.settle)
        ++s.startupXruns;
      else
      {
        s.xrunsAt.push_back(read);
        ++s.underruns;
        s.underrunFrames += static_cast<size_t>(f);
      }
      if (s.stopOnXrun && read >= s.settle)
      {
        ok = true;
        return complete(read);
      }
    }

    // Top the playback queue up to 'prefill' frames ahead of the capture.
    const size_t target = read + s.prefill;
    if (written >= target)
      continue;
    n = static_cast<snd_pcm_sframes_t>(std::min(target - written, buf.size() / nch));
    for (size_t j = 0; j < static_cast<size_t>(n); ++j)
    {
      const size_t pos = written + j;
      if (pos >= s.burstPlayPos(0) && (pos - s.burstPlayPos(0)) % s.capLen == 0)
      {
        const size_t i = (pos - s.burstPlayPos(0)) / s.capLen;
        if (i < s.runs)
          s.burstWrittenAt[i] = read;
      }
      const int32_t v = s.playSample(pos);
      for (unsigned int c = 0; c < nch; ++c)
        buf[j * nch + c] = v;
    }
    if (!writeAll(s, buf.data(), static_cast<size_t>(n)))
    {
      if (!g_stop)
        std::fprintf(stderr, "at capture frame %zu\n", read);
      return complete(read);
    }
    written += static_cast<size_t>(n);
  }
  ok = true;
  return s.runs;
}

// Finds the burst in one captured channel.
static ChannelResult analyze(const Setup& s, const std::vector<int32_t>& capData, unsigned int ch,
                             const std::vector<cplx>& burstSpectrum)
{
  ChannelResult res;
  const size_t  nfft = burstSpectrum.size();
  const size_t  len  = s.burst.size();

  // Captured channel, normalized to full scale, DC removed.
  std::vector<cplx> x(nfft, 0.0);
  double            mean = 0;
  for (size_t i = 0; i < s.capLen; ++i)
  {
    const int32_t v = capData[i * s.nch + ch];
    if (v >= 0x7fff0000 || v <= -0x7fff0000)
      res.clipped = true;
    x[i] = static_cast<double>(v) / 2147483648.0;
    mean += x[i].real();
  }
  mean /= static_cast<double>(s.capLen);
  for (size_t i = 0; i < s.capLen; ++i)
    x[i] -= mean;

  // r[k] = sum_n x[n + k] * burst[n]
  fft(x, false);
  for (size_t i = 0; i < nfft; ++i)
    x[i] *= std::conj(burstSpectrum[i]);
  fft(x, true);

  const size_t kMax = s.capLen - len;  // last full overlap
  size_t       kPk  = 0;
  double       pk   = 0;
  for (size_t k = 0; k <= kMax; ++k)
    if (std::abs(x[k].real()) > pk)
    {
      pk  = std::abs(x[k].real());
      kPk = k;
    }
  res.inverted = x[kPk].real() < 0;

  // Sub-sample peak by parabolic interpolation on the (sign-corrected) values.
  double frac = 0;
  if (kPk > 0 && kPk < kMax)
  {
    const double sign = res.inverted ? -1.0 : 1.0;
    const double ym   = sign * x[kPk - 1].real();
    const double y0   = sign * x[kPk].real();
    const double yp   = sign * x[kPk + 1].real();
    const double den  = ym - 2.0 * y0 + yp;
    if (den < 0)
      frac = 0.5 * (ym - yp) / den;
  }
  res.pos = static_cast<double>(kPk) + frac;

  // Quality: peak over RMS of the correlation away from the peak.
  const size_t guard = 256;
  double       sum   = 0;
  size_t       cnt   = 0;
  for (size_t k = 0; k <= kMax; ++k)
    if (k + guard < kPk || k > kPk + guard)
    {
      sum += x[k].real() * x[k].real();
      ++cnt;
    }
  const double rms = cnt ? std::sqrt(sum / static_cast<double>(cnt)) : 0;
  res.quality      = rms > 0 ? 20.0 * std::log10(pk / rms) : 999.0;

  // Loop gain: the peak equals gain * burst energy for a flat-band loop.
  double energy = 0;
  for (double v : s.burst)
    energy += v * v;
  res.gain = pk > 0 ? 20.0 * std::log10(pk / energy) : -999.0;
  return res;
}

// ---------------------------------------------------------------------------

struct Options
{
  long   rate = 48000, channels = 2, runs = 5, burstLen = 8192, period = 512, buffer = 4096;
  double levelDb = -12, maxMs = 500;
};

// Opens and configures both devices and links them if possible. On failure
// everything opened is closed again.
static bool openDevices(Setup& s, const char* source, const char* sink, const Options& o, bool verbose)
{
  s.nch = static_cast<unsigned int>(o.channels);
  int err;
  if ((err = snd_pcm_open(&s.cap, source, SND_PCM_STREAM_CAPTURE, 0)) < 0)
  {
    std::fprintf(stderr, "cannot open '%s' for capture: %s\n(arguments: <source> <sink>, capture device first)\n",
                 source, snd_strerror(err));
    return false;
  }
  if ((err = snd_pcm_open(&s.play, sink, SND_PCM_STREAM_PLAYBACK, 0)) < 0)
  {
    std::fprintf(stderr, "cannot open '%s' for playback: %s\n(arguments: <source> <sink>, capture device first)\n",
                 sink, snd_strerror(err));
    snd_pcm_close(s.cap);
    return false;
  }
  auto closeBoth = [&]
  {
    snd_pcm_close(s.cap);
    snd_pcm_close(s.play);
  };

  unsigned int      capRate = static_cast<unsigned int>(o.rate), playRate = capRate;
  snd_pcm_uframes_t capPeriod = static_cast<snd_pcm_uframes_t>(o.period), capBuffer = static_cast<snd_pcm_uframes_t>(o.buffer);
  snd_pcm_uframes_t playPeriod = capPeriod, playBuffer = capBuffer;
  if (!configure(s.cap, source, capRate, s.nch, capPeriod, capBuffer) || !configure(s.play, sink, playRate, s.nch, playPeriod, playBuffer))
  {
    closeBoth();
    return false;
  }
  if (capRate != playRate)
  {
    std::fprintf(stderr, "rate mismatch: source runs at %u Hz, sink at %u Hz\n", capRate, playRate);
    closeBoth();
    return false;
  }
  if (verbose && capRate != static_cast<unsigned int>(o.rate))
    std::fprintf(stderr, "note: requested %ld Hz, devices run at %u Hz\n", o.rate, capRate);
  s.rate       = capRate;
  s.period     = capPeriod;
  s.playPeriod = playPeriod;
  s.playBuffer = playBuffer;
  s.capBuffer  = capBuffer;

  s.linked = snd_pcm_link(s.cap, s.play) == 0;

  // Keep the playback buffer full, as a full-duplex application (JACK) does.
  s.prefill = s.playBuffer;
  if (verbose && (capPeriod != playPeriod || capBuffer != playBuffer))
    std::fprintf(stderr, "note: capture got period %lu / buffer %lu, playback %lu / %lu\n",
                 static_cast<unsigned long>(capPeriod), static_cast<unsigned long>(capBuffer),
                 static_cast<unsigned long>(playPeriod), static_cast<unsigned long>(playBuffer));
  return true;
}

struct Outcome
{
  bool                ok           = false;         // no ALSA error, not interrupted
  size_t              xruns        = 0;             // after the startup phase
  size_t              startupXruns = 0;             // during the first 0.5 s, ignored
  size_t              overruns = 0, underruns = 0;  // capture / playback, after the startup phase
  size_t              valid   = 0;                  // windows without XRUN and with quality >= 20 dB on every input
  size_t              windows = 0;                  // windows captured
  unsigned long       period = 0, buffer = 0;
  double              seconds = 0;      // stream time until the end (or the first XRUN)
  std::vector<double> codecMs, userMs;  // mean per input over the valid windows (NAN if none)
};

static double mean(const std::vector<double>& v)
{
  if (v.empty())
    return NAN;
  double sum = 0;
  for (double x : v)
    sum += x;
  return sum / static_cast<double>(v.size());
}

// Opens and configures both devices, starts the streams once, measures
// o.runs windows, stops the streams and closes the devices. 'verbose' prints
// the full report; 'stopOnXrun' ends the series at the first XRUN.
static Outcome measure(const char* source, const char* sink, const Options& o, bool verbose, bool stopOnXrun)
{
  Outcome out;
  Setup   s;
  s.stopOnXrun = stopOnXrun;

  if (!openDevices(s, source, sink, o, verbose))
    return out;
  out.period    = s.playPeriod;
  out.buffer    = s.playBuffer;
  auto closeAll = [&]
  {
    stopStreams(s);
    snd_pcm_close(s.cap);
    snd_pcm_close(s.play);
  };

  // --- stimulus -----------------------------------------------------------
  // Uniform pseudo-random noise from a fixed-seed xorshift generator, so every
  // run plays the same burst. Its autocorrelation is a single sharp peak.
  const double amp = std::pow(10.0, o.levelDb / 20.0);
  s.burst.resize(static_cast<size_t>(o.burstLen));
  uint32_t rng = 0x12345678u;
  for (auto& v : s.burst)
  {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    v = amp * (static_cast<double>(rng) / 2147483648.0 - 1.0);
  }

  s.burstInt.resize(s.burst.size());
  for (size_t i = 0; i < s.burst.size(); ++i)
    s.burstInt[i] = static_cast<int32_t>(std::lround(s.burst[i] * 2147483647.0));

  s.lead              = s.rate / 20;  // 50 ms of silence first: lets negative lags show up
  const size_t maxLag = static_cast<size_t>(o.maxMs * 1e-3 * s.rate);
  s.capLen            = s.lead + s.prefill + s.burst.size() + maxLag;
  s.settle            = s.rate / 2;  // let the codec settle after the start
  // Whole periods, so every burst starts at the beginning of a write.
  auto roundUp = [&](size_t v)
  { return (v + s.period - 1) / s.period * s.period; };
  s.lead   = roundUp(s.lead);
  s.capLen = roundUp(s.capLen);
  s.settle = roundUp(s.settle);
  s.runs   = static_cast<size_t>(o.runs);
  // Within a window the burst starts at playback position lead + prefill.
  const size_t burstPlayPos = s.lead + s.prefill;

  const size_t      nfft = nextPow2(s.capLen + s.burst.size());
  std::vector<cplx> burstSpectrum(nfft, 0.0);
  for (size_t i = 0; i < s.burst.size(); ++i)
    burstSpectrum[i] = s.burst[i];
  fft(burstSpectrum, false);

  if (verbose)
  {
    std::printf("'%s' -> '%s': %u ch, %u Hz, period %lu, buffer %lu, burst %zu frames at %.1f dBFS\n",
                sink, source, s.nch, s.rate, static_cast<unsigned long>(s.period),
                static_cast<unsigned long>(s.playBuffer), s.burst.size(), o.levelDb);
    std::printf("streams %s\n", s.linked ? "linked (common start trigger)" : "NOT linked: corrected by trigger timestamps");
    std::printf("period %.3f ms, playback buffer kept full: %.3f ms\n\n", s.period * 1000.0 / s.rate,
                s.prefill * 1000.0 / s.rate);
    std::printf("measuring %zu windows (%.1f s), streams run continuously\n", s.runs,
                static_cast<double>(s.winStart(s.runs)) / s.rate);
    std::fflush(stdout);
  }

  // --- measure ------------------------------------------------------------
  const double                      msPerFrame = 1000.0 / s.rate;
  double                            trigOffset = 0;
  std::vector<std::vector<int32_t>> windows;
  const size_t                      done = run(s, windows, trigOffset, out.ok);
  stopStreams(s);
  out.xruns        = s.xrunsAt.size();
  out.startupXruns = s.startupXruns;
  out.overruns     = s.overruns;
  out.underruns    = s.underruns;
  out.windows      = done;
  out.seconds      = static_cast<double>(s.readEnds.empty() ? 0 : s.readEnds.back()) / s.rate;
  if (verbose)
  {
    std::printf("trigger offset capture - playback %+.3f ms\n", trigOffset * 1e3);
    std::printf("xruns: %zu capture overruns (%zu frames skipped), %zu playback underruns (%zu frames)\n",
                s.overruns, s.overrunFrames, s.underruns, s.underrunFrames);
    std::printf("       plus %zu during the first %.1f s (startup, ignored)\n\n", s.startupXruns,
                static_cast<double>(s.settle) / s.rate);
  }

  std::vector<std::vector<double>> codecMs(s.nch), userMs(s.nch);
  for (size_t w = 0; w < done; ++w)
  {
    const std::vector<int32_t> capData = std::move(windows[w]);
    if (!s.windowValid(w))
    {
      if (verbose)
        std::printf("run %zu: XRUN in this window, discarded\n", w + 1);
      continue;
    }
    if (verbose)
      std::printf("run %zu:\n", w + 1);
    bool allGood = true;
    for (unsigned int c = 0; c < s.nch; ++c)
    {
      const ChannelResult r     = analyze(s, capData, c, burstSpectrum);
      const double        codec = r.pos - static_cast<double>(burstPlayPos) + trigOffset * s.rate;
      // User view: the readi() that returns the burst's first frame ends at the
      // first read end beyond that frame.
      const size_t frame = s.winStart(w) + static_cast<size_t>(std::max(0.0, std::floor(r.pos + 0.5)));
      const auto   it    = std::upper_bound(s.readEnds.begin(), s.readEnds.end(), frame);
      const bool   known = it != s.readEnds.end() && s.burstWrittenAt[w] != std::numeric_limits<size_t>::max();
      const double user  = known ? static_cast<double>(*it - s.burstWrittenAt[w]) : NAN;
      if (verbose)
      {
        std::printf("  in %u: codec %8.2f frames = %7.3f ms   user %7.0f frames = %8.3f ms", c + 1, codec,
                    codec * msPerFrame, user, user * msPerFrame);
        std::printf("   gain %+5.1f dB   quality %4.1f dB%s%s%s\n", r.gain, r.quality,
                    r.inverted ? "  inverted" : "", r.clipped ? "  CLIPPED" : "",
                    r.quality < 20 ? "  (no loopback signal?)" : "");
      }
      if (r.quality >= 20)
      {
        codecMs[c].push_back(codec * msPerFrame);
        if (known)
          userMs[c].push_back(user * msPerFrame);
      }
      else
        allGood = false;
    }
    if (allGood)
      ++out.valid;
  }
  for (unsigned int c = 0; c < s.nch; ++c)
  {
    out.codecMs.push_back(mean(codecMs[c]));
    out.userMs.push_back(mean(userMs[c]));
  }

  // --- summary ------------------------------------------------------------
  auto stats = [&](const char* what, unsigned int c, const std::vector<double>& v)
  {
    if (v.empty())
    {
      std::printf("  in %u %-5s: no valid measurement\n", c + 1, what);
      return;
    }
    const auto mm = std::minmax_element(v.begin(), v.end());
    std::printf("  in %u %-5s: mean %8.3f ms (%8.2f frames)   min %8.3f   max %8.3f   n=%zu\n", c + 1, what,
                mean(v), mean(v) / msPerFrame, *mm.first, *mm.second, v.size());
  };
  if (verbose && done > 1)
  {
    std::printf("\nsummary (runs with quality >= 20 dB):\n");
    for (unsigned int c = 0; c < s.nch; ++c)
    {
      stats("codec", c, codecMs[c]);
      stats("user", c, userMs[c]);
    }
  }

  closeAll();
  return out;
}

// Statistics of one stream's hardware pointer: how many frames each pointer
// update moved it, and the time between updates.
struct PointerStats
{
  bool                started = false;
  size_t              lastPos = 0;
  double              lastT   = 0;
  std::vector<size_t> chunks;
  std::vector<double> intervalsUs;

  void observe(size_t pos, double t, bool record)
  {
    if (started && pos != lastPos && record)
    {
      chunks.push_back(pos - lastPos);
      intervalsUs.push_back((t - lastT) * 1e6);
    }
    if (!started || pos != lastPos)
    {
      lastPos = pos;
      lastT   = t;
      started = true;
    }
  }

  void print(const char* name, unsigned int rate, snd_pcm_uframes_t buffer) const
  {
    if (chunks.empty())
    {
      std::printf("%s: no pointer updates recorded\n", name);
      return;
    }
    auto pct = [](std::vector<double> v, double q)
    {
      std::sort(v.begin(), v.end());
      return v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size())))];
    };
    std::vector<double> c(chunks.begin(), chunks.end());
    std::printf("%s: %zu pointer updates\n", name, chunks.size());
    std::printf("  frames per update: min %.0f  median %.0f  p99 %.0f  max %.0f   (buffer %lu)\n", pct(c, 0), pct(c, 0.5),
                pct(c, 0.99), pct(c, 1.0), static_cast<unsigned long>(buffer));
    std::printf("  time between updates: min %.0f  median %.0f  p99 %.0f  max %.0f us   (%.1f us per frame)\n",
                pct(intervalsUs, 0), pct(intervalsUs, 0.5), pct(intervalsUs, 0.99), pct(intervalsUs, 1.0), 1e6 / rate);

    // The most frequent update sizes.
    std::vector<std::pair<size_t, size_t>> hist;  // size, count
    std::vector<size_t>                    sorted = chunks;
    std::sort(sorted.begin(), sorted.end());
    for (size_t v : sorted)
      if (!hist.empty() && hist.back().first == v)
        ++hist.back().second;
      else
        hist.push_back({ v, 1 });
    std::sort(hist.begin(), hist.end(), [](const auto& a, const auto& b)
              { return a.second > b.second; });
    std::printf("  most frequent:");
    for (size_t i = 0; i < hist.size() && i < 6; ++i)
      std::printf("  %zu fr %.1f%%", hist[i].first, 100.0 * static_cast<double>(hist[i].second) / static_cast<double>(chunks.size()));
    std::printf("\n");
  }
};

static double nowSeconds()
{
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

// Probe mode: runs the full-duplex loop with silence for 'seconds' and polls
// both hardware pointers as fast as possible (one CPU core busy), recording
// how many frames each pointer update delivers (capture) or consumes
// (playback) and how often updates happen. A capture update larger than the
// free buffer space is an overrun, whatever the application does.
static int probe(const char* source, const char* sink, const Options& o, double seconds)
{
  Setup s;
  if (!openDevices(s, source, sink, o, true))
    return 1;
  auto closeAll = [&]
  {
    stopStreams(s);
    snd_pcm_close(s.cap);
    snd_pcm_close(s.play);
  };
  std::printf("probing '%s' -> '%s': %u ch, %u Hz, period %lu, buffer %lu, for %.1f s (+0.5 s startup, not counted)\n",
              sink, source, s.nch, s.rate, static_cast<unsigned long>(s.period),
              static_cast<unsigned long>(s.playBuffer), seconds);
  std::fflush(stdout);

  double trig = 0;
  if (!startStreams(s, trig))
  {
    closeAll();
    return 1;
  }
  snd_pcm_nonblock(s.cap, 1);
  snd_pcm_nonblock(s.play, 1);

  std::vector<int32_t> buf(std::max<size_t>(s.period, s.prefill) * s.nch, 0);
  PointerStats         capStats, playStats;
  size_t               read = 0, written = s.prefill;
  size_t               overruns = 0, underruns = 0, startupXruns = 0;
  const double         t0 = nowSeconds();
  int                  rc = 0;
  for (;;)
  {
    const double t = nowSeconds();
    if (g_stop || t - t0 > 0.5 + seconds)
      break;
    const bool record = t - t0 >= 0.5;

    // capture pointer
    const snd_pcm_sframes_t ca = snd_pcm_avail(s.cap);
    if (ca < 0)
    {
      std::fprintf(stderr, "capture: %s\n", snd_strerror(static_cast<int>(ca)));
      rc = 1;
      break;
    }
    // hardware position = read + avail; skipping frames does not change it
    capStats.observe(read + static_cast<size_t>(ca), t, record);
    if (static_cast<snd_pcm_uframes_t>(ca) > s.capBuffer)
    {
      const snd_pcm_sframes_t f = snd_pcm_forward(s.cap, static_cast<snd_pcm_uframes_t>(ca) - s.capBuffer + s.period);
      if (f > 0)
        read += static_cast<size_t>(f);
      ++(record ? overruns : startupXruns);
      continue;
    }

    // playback pointer: frames consumed so far
    const snd_pcm_sframes_t pa = snd_pcm_avail(s.play);
    if (pa < 0)
    {
      std::fprintf(stderr, "playback: %s\n", snd_strerror(static_cast<int>(pa)));
      rc = 1;
      break;
    }
    // frames consumed = written - queued; skipping frames does not change it
    playStats.observe(written + static_cast<size_t>(pa) - s.playBuffer, t, record);
    if (static_cast<snd_pcm_uframes_t>(pa) > s.playBuffer)
    {
      const snd_pcm_sframes_t f = snd_pcm_forward(s.play, static_cast<snd_pcm_uframes_t>(pa) - s.playBuffer);
      if (f > 0)
        written += static_cast<size_t>(f);
      ++(record ? underruns : startupXruns);
      continue;
    }

    // keep the duplex loop going: read whole periods, top up playback with silence
    if (static_cast<snd_pcm_uframes_t>(ca) >= s.period)
    {
      const snd_pcm_sframes_t n = snd_pcm_readi(s.cap, buf.data(), s.period);
      if (n > 0)
        read += static_cast<size_t>(n);
    }
    const size_t target = read + s.prefill;
    if (written < target)
    {
      std::fill(buf.begin(), buf.end(), 0);
      const snd_pcm_sframes_t w = snd_pcm_writei(s.play, buf.data(), std::min(target - written, buf.size() / s.nch));
      if (w > 0)
        written += static_cast<size_t>(w);
    }
  }

  std::printf("\n");
  capStats.print("capture ", s.rate, s.capBuffer);
  playStats.print("playback", s.rate, s.playBuffer);
  std::printf("\nxruns: %zu capture overruns, %zu playback underruns (plus %zu during startup)\n", overruns,
              underruns, startupXruns);
  closeAll();
  if (rc == 0 && overruns + underruns > 0)
    rc = 2;
  return rc;
}

// Finds the smallest playback buffer (and, for it, the largest period) that
// runs 'trials' series of measurements in a row without an XRUN. Candidates
// are period = 2^k (16 .. maxBuffer / 2) with buffer = 2, 3 or 4 periods,
// tried in order of increasing buffer. A trial ends at its first XRUN.
static int optimize(const char* source, const char* sink, const Options& base, long trials, long maxBuffer)
{
  struct Candidate
  {
    long period, buffer;
  };
  std::vector<Candidate> cands;
  for (long p = 16; p * 2 <= maxBuffer; p *= 2)
    for (long k = 2; k <= 4 && p * k <= maxBuffer; ++k)
      cands.push_back({ p, p * k });
  std::stable_sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b)
                   { return a.buffer != b.buffer ? a.buffer < b.buffer : a.period > b.period; });

  std::printf("optimizing '%s' -> '%s': smallest buffer first, each setting must pass %ld trials of %ld\n"
              "measurements without an XRUN (a trial ends at its first XRUN; XRUNs in the\n"
              "first 0.5 s are ignored and shown as ok(n))\n\n",
              sink, source, trials, base.runs);
  std::printf("  period  buffer   result\n");
  for (const Candidate& c : cands)
  {
    Options o = base;
    o.period  = c.period;
    o.buffer  = c.buffer;
    std::printf("  %6ld  %6ld   ", c.period, c.buffer);
    std::fflush(stdout);
    long    passed = 0;
    Outcome last;
    for (; passed < trials && !g_stop; ++passed)
    {
      last = measure(source, sink, o, false, true);
      if (!last.ok)
      {
        if (g_stop)
          break;
        std::printf("ALSA error, giving up\n");
        return 1;
      }
      if (last.period != static_cast<unsigned long>(c.period) || last.buffer != static_cast<unsigned long>(c.buffer))
        break;
      if (last.xruns > 0)
        break;
      if (last.valid < last.windows)
      {
        std::printf("no loopback signal (quality < 20 dB), giving up\n");
        return 1;
      }
      std::printf(last.startupXruns ? "ok(%zu) " : "ok ", last.startupXruns);
      std::fflush(stdout);
    }
    if (g_stop)
    {
      std::printf("interrupted\n");
      return 1;
    }
    if (last.period != static_cast<unsigned long>(c.period) || last.buffer != static_cast<unsigned long>(c.buffer))
    {
      std::printf("not supported (got period %lu, buffer %lu)\n", last.period, last.buffer);
      continue;
    }
    if (passed < trials)
    {
      const char* kind = last.overruns && last.underruns ? "capture overrun + playback underrun"
          : last.overruns                                ? "capture overrun"
                                                         : "playback underrun";
      std::printf("XRUN (%s) after %.1f s in trial %ld\n", kind, last.seconds, passed + 1);
      continue;
    }

    const double ms = 1000.0 / base.rate;
    std::printf("-> passed\n\n");
    std::printf("smallest working setting: -p %ld -b %ld  (period %.3f ms, buffer %.3f ms)\n", c.period, c.buffer,
                c.period * ms, c.buffer * ms);
    for (size_t ch = 0; ch < last.codecMs.size(); ++ch)
      std::printf("  in %zu: codec %.3f ms, user round trip %.3f ms\n", ch + 1, last.codecMs[ch], last.userMs[ch]);
    std::printf("With normal scheduling this setting has little margin; for long sessions use\n"
                "the next larger buffer, or run with real-time priority.\n");
    return 0;
  }
  std::printf("\nno setting up to a buffer of %ld frames passed\n", maxBuffer);
  return 1;
}

int main(int argc, char** argv)
{
  Options o;
  bool    optimizeMode = false;
  bool    runsGiven = false, maxGiven = false, bufferGiven = false;
  long    trials       = 3;
  double  probeSeconds = 0;

  static const option longOpts[] = {
    { "help", no_argument, nullptr, 'H' },
    { nullptr, 0, nullptr, 0 },
  };

  int opt;
  while ((opt = getopt_long(argc, argv, "s:c:n:a:L:m:p:b:Ot:W:", longOpts, nullptr)) != -1)
  {
    bool ok = true;
    switch (opt)
    {
      case 's':
        ok = parseLong(optarg, o.rate) && o.rate > 0;
        break;
      case 'c':
        ok = parseLong(optarg, o.channels) && o.channels > 0;
        break;
      case 'n':
        ok        = parseLong(optarg, o.runs) && o.runs > 0 && o.runs <= 100;
        runsGiven = true;
        break;
      case 'a':
        ok = parseDouble(optarg, o.levelDb) && o.levelDb <= 0;
        break;
      case 'L':
        ok = parseLong(optarg, o.burstLen) && o.burstLen >= 256;
        break;
      case 'm':
        ok       = parseDouble(optarg, o.maxMs) && o.maxMs > 0;
        maxGiven = true;
        break;
      case 'p':
        ok = parseLong(optarg, o.period) && o.period > 0;
        break;
      case 'b':
        ok          = parseLong(optarg, o.buffer) && o.buffer > 0;
        bufferGiven = true;
        break;
      case 'O':
        optimizeMode = true;
        break;
      case 't':
        ok = parseLong(optarg, trials) && trials > 0;
        break;
      case 'W':
        ok = parseDouble(optarg, probeSeconds) && probeSeconds > 0;
        break;
      case 'H':
        usage(argv[0]);
        return 0;
      default:
        usage(argv[0]);
        return 1;
    }
    if (!ok)
    {
      std::fprintf(stderr, "invalid value for -%c: %s\n", opt, optarg);
      return 1;
    }
  }
  if (argc - optind != 2)
  {
    usage(argv[0]);
    return 1;
  }
  const char* source = argv[optind];
  const char* sink   = argv[optind + 1];

  // --- signal handling: no SA_RESTART so blocking reads return -EINTR ------
  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_handler = onSignal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);

  // Real-time scheduling and locked memory make small periods possible.
  sched_param sp {};
  sp.sched_priority = 70;
  const bool rt     = sched_setscheduler(0, SCHED_FIFO, &sp) == 0;
  const bool locked = mlockall(MCL_CURRENT | MCL_FUTURE) == 0;
  std::printf("scheduling %s, memory %s\n", rt ? "SCHED_FIFO 70" : "normal (no rtprio)",
              locked ? "locked" : "not locked");

  if (probeSeconds > 0)
    return probe(source, sink, o, probeSeconds);

  if (optimizeMode)
  {
    // Shorter windows: the codec latency is far below a millisecond.
    if (!runsGiven)
      o.runs = 10;
    if (!maxGiven)
      o.maxMs = 20;
    return optimize(source, sink, o, trials, bufferGiven ? o.buffer : 4096);
  }

  const Outcome out = measure(source, sink, o, true, false);
  if (!out.ok)
    return 1;
  return out.xruns > 0 ? 2 : 0;
}
