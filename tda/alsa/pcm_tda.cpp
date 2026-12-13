// pcm_tda.cpp: ALSA external filter plugin ("type tda") for time-domain averaging.
//
// Pass-through until tda-ctrl starts the averaging. From then on, the plugin feeds every frame into a
// tda::Averager and outputs, for each position in the block, the running average of all complete
// blocks instead of the incoming frame. The average is updated with every block, so the noise keeps
// dropping. Until the first block (after the skipped ones) is complete, the input passes through.
// Bypass outputs the input while the averaging continues; hold pauses the averaging (from the next
// block boundary on) and keeps outputting the frozen average. Works on playback and capture streams.
//
// Sample formats: S16, S24 (in 32 bit), S24_3LE, S32, FLOAT; client and slave use the same format.
// Integer formats are averaged exactly (see tda.hpp). Put a "plug" in front of the plugin for others.
//
// Control and status go through shared memory /dev/shm/alsa-tda-<name> (tda_shm.hpp).
// A new start (start, reset) or a stream (re)start (prepare, e.g. after an xrun) restarts the averaging.
//
// Config:
//   pcm.x {
//     type tda
//     slave.pcm "plughw:0"     # where the processed audio goes (playback) or comes from (capture)
//     name "default"           # optional, selects the shared-memory block
//   }

#include "tda.hpp"
#include "tda_shm.hpp"

#include <alsa/asoundlib.h>
#include <alsa/pcm_external.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace
{
  using tda::shm::State;
  using ShmError = tda::shm::Error;

  constexpr unsigned kFormats[] = { SND_PCM_FORMAT_S16, SND_PCM_FORMAT_S24, SND_PCM_FORMAT_S24_3LE, SND_PCM_FORMAT_S32,
                                    SND_PCM_FORMAT_FLOAT };

  // word size of an integer format, 0 for float, -1 for unsupported
  int formatBits(snd_pcm_format_t f) noexcept
  {
    switch (f)
    {
      case SND_PCM_FORMAT_S16:
        return 16;
      case SND_PCM_FORMAT_S24:
      case SND_PCM_FORMAT_S24_3LE:
        return 24;
      case SND_PCM_FORMAT_S32:
        return 32;
      case SND_PCM_FORMAT_FLOAT:
        return 0;
      default:
        return -1;
    }
  }

  struct Plugin
  {
    snd_pcm_extplug_t ext {};
    tda::shm::Block  *shm = nullptr;

    std::unique_ptr<tda::Averager> avg;
    bool                           restart = true;  // (re)start the averaging at the next transfer if running
    std::uint32_t                  seenSeq = 0;     // startSeq of the current run
    int                            bits    = -1;
    bool                           bypass  = false;  // output the input, keep averaging
    tda::shm::Status               status {};

    std::vector<std::int64_t> inInt, outInt;  // interleaved scratch buffers
    std::vector<double>       inFloat, outFloat;
  };

  char *sampleAddress(snd_pcm_channel_area_t const &a, snd_pcm_uframes_t frame) noexcept
  {
    return static_cast<char *>(a.addr) + (a.first + a.step * frame) / 8;
  }

  // reads frames [offset, offset + frames) of all channels into interleaved values
  void gather(snd_pcm_format_t f, unsigned channels, snd_pcm_channel_area_t const *areas, snd_pcm_uframes_t offset,
              std::size_t frames, std::int64_t *dst) noexcept
  {
    for (unsigned c = 0; c < channels; ++c)
      for (std::size_t i = 0; i < frames; ++i)
      {
        char const  *p = sampleAddress(areas[c], offset + i);
        std::int64_t v;
        if (f == SND_PCM_FORMAT_S16)
        {
          std::int16_t s;
          std::memcpy(&s, p, sizeof(s));
          v = s;
        }
        else if (f == SND_PCM_FORMAT_S24_3LE)
        {
          auto const *b = reinterpret_cast<unsigned char const *>(p);
          v             = static_cast<std::int32_t>(static_cast<std::uint32_t>(b[0] | b[1] << 8 | b[2] << 16) << 8) >> 8;
        }
        else
        {
          std::int32_t s;
          std::memcpy(&s, p, sizeof(s));
          v = f == SND_PCM_FORMAT_S24 ? static_cast<std::int32_t>(static_cast<std::uint32_t>(s) << 8) >> 8 : s;
        }
        dst[i * channels + c] = v;
      }
  }

  void gather(unsigned channels, snd_pcm_channel_area_t const *areas, snd_pcm_uframes_t offset, std::size_t frames,
              double *dst) noexcept
  {
    for (unsigned c = 0; c < channels; ++c)
      for (std::size_t i = 0; i < frames; ++i)
      {
        float s;
        std::memcpy(&s, sampleAddress(areas[c], offset + i), sizeof(s));
        dst[i * channels + c] = s;
      }
  }

  // writes interleaved values, clipped to the word size
  void scatter(snd_pcm_format_t f, int bits, unsigned channels, snd_pcm_channel_area_t const *areas, snd_pcm_uframes_t offset,
               std::size_t frames, std::int64_t const *src) noexcept
  {
    std::int64_t const hi = (std::int64_t { 1 } << (bits - 1)) - 1;
    for (unsigned c = 0; c < channels; ++c)
      for (std::size_t i = 0; i < frames; ++i)
      {
        char *const  p = sampleAddress(areas[c], offset + i);
        std::int64_t v = std::clamp(src[i * channels + c], -hi - 1, hi);
        if (f == SND_PCM_FORMAT_S16)
        {
          auto const s = static_cast<std::int16_t>(v);
          std::memcpy(p, &s, sizeof(s));
        }
        else if (f == SND_PCM_FORMAT_S24_3LE)
        {
          auto *b = reinterpret_cast<unsigned char *>(p);
          b[0]    = static_cast<unsigned char>(v);
          b[1]    = static_cast<unsigned char>(v >> 8);
          b[2]    = static_cast<unsigned char>(v >> 16);
        }
        else
        {
          auto const s = static_cast<std::int32_t>(v);  // S24: sign-extended into the upper byte
          std::memcpy(p, &s, sizeof(s));
        }
      }
  }

  void scatter(unsigned channels, snd_pcm_channel_area_t const *areas, snd_pcm_uframes_t offset, std::size_t frames,
               double const *src) noexcept
  {
    for (unsigned c = 0; c < channels; ++c)
      for (std::size_t i = 0; i < frames; ++i)
      {
        auto const s = static_cast<float>(src[i * channels + c]);
        std::memcpy(sampleAddress(areas[c], offset + i), &s, sizeof(s));
      }
  }

  void updateNoise(Plugin &p)
  {
    auto const est     = p.avg->noise();
    p.status.estimates = static_cast<std::uint32_t>(std::min<std::size_t>(est.size(), tda::shm::kMaxChannels));
    for (unsigned c = 0; c < p.status.estimates; ++c)
    {
      p.status.inputNoise[c]    = est[c].inputNoise;
      p.status.residualNoise[c] = est[c].residualNoise;
      p.status.signal[c]        = est[c].signal;
    }
  }

  // follows the control fields: start, restart or stop the averaging
  void syncControl(Plugin &p)
  {
    bool const          run = p.shm->run.load(std::memory_order_acquire) != 0;
    std::uint32_t const seq = p.shm->startSeq.load(std::memory_order_acquire);
    if (!run)
    {
      p.avg.reset();
      p.status.state = State::Idle;
      p.status.error = ShmError::None;
      p.seenSeq      = seq;
      return;
    }
    if (seq == p.seenSeq && !p.restart)
      return;

    p.seenSeq           = seq;
    p.restart           = false;
    p.status.blockSize  = p.shm->blockSize.load(std::memory_order_relaxed);
    p.status.skipBlocks = p.shm->skipBlocks.load(std::memory_order_relaxed);
    p.status.blocks = p.status.skipped = p.status.position = p.status.pausedBlocks = 0;
    p.status.paused                                                                = 0;
    p.status.estimates                                                             = 0;
    p.status.error                                                                 = ShmError::None;

    bool const        fits = p.status.blockSize <= std::numeric_limits<std::size_t>::max() / std::max(1u, p.ext.channels);
    tda::Config const config { .blockSize  = fits ? static_cast<std::size_t>(p.status.blockSize) : 0,
                               .channels   = p.ext.channels,
                               .inputBits  = static_cast<unsigned>(std::max(p.bits, 0)),
                               .skipBlocks = p.status.skipBlocks };
    auto const        same = [&](tda::Config const &c)
    { return c.blockSize == config.blockSize && c.channels == config.channels && c.inputBits == config.inputBits && c.skipBlocks == config.skipBlocks; };
    if (p.avg && same(p.avg->config()))
      p.avg->reset();  // e.g. after an xrun: no new allocation in the audio thread
    else
    {
      p.avg.reset();
      if (p.bits < 0)
        p.status.error = ShmError::Format;
      else if (p.status.blockSize == 0)
        p.status.error = ShmError::NoBlockSize;
      else if (!fits)
        p.status.error = ShmError::TooLarge;
      else
      {
        try
        {
          p.avg = std::make_unique<tda::Averager>(config);
        }
        catch (std::exception const &)  // bad_alloc, length_error
        {
          p.status.error = ShmError::NoMemory;
        }
      }
    }
    p.status.state = p.avg ? State::Skipping : State::Error;
  }

  // one segment within a block: output the average (or the input before the first block), then add the input
  void processSegment(Plugin &p, snd_pcm_channel_area_t const *dst, snd_pcm_uframes_t dstOffset, snd_pcm_channel_area_t const *src,
                      snd_pcm_uframes_t srcOffset, std::size_t frames)
  {
    auto const       &ext   = p.ext;
    unsigned const    ch    = ext.channels;
    std::size_t const n     = frames * ch;
    std::size_t const first = p.avg->pendingFrames() * ch;

    if (p.bits > 0)
    {
      if (p.inInt.size() < n)
      {
        p.inInt.resize(n);
        p.outInt.resize(n);
      }
      gather(ext.format, ch, src, srcOffset, frames, p.inInt.data());
      if (p.avg->blocks() && !p.bypass)  // before adding: the average of the blocks so far
      {
        p.avg->average(std::span(p.outInt.data(), n), static_cast<unsigned>(p.bits), first);
        scatter(ext.format, p.bits, ch, dst, dstOffset, frames, p.outInt.data());
      }
      else
        snd_pcm_areas_copy(dst, dstOffset, src, srcOffset, ch, frames, ext.format);
      p.avg->add(std::span<std::int64_t const>(p.inInt.data(), n));
    }
    else
    {
      if (p.inFloat.size() < n)
      {
        p.inFloat.resize(n);
        p.outFloat.resize(n);
      }
      gather(ch, src, srcOffset, frames, p.inFloat.data());
      if (p.avg->blocks() && !p.bypass)  // before adding: the average of the blocks so far
      {
        p.avg->average(std::span(p.outFloat.data(), n), first);
        scatter(ch, dst, dstOffset, frames, p.outFloat.data());
      }
      else
        snd_pcm_areas_copy(dst, dstOffset, src, srcOffset, ch, frames, ext.format);
      p.avg->add(std::span<double const>(p.inFloat.data(), n));
    }
  }

  snd_pcm_sframes_t tdaTransfer(snd_pcm_extplug_t *ext, snd_pcm_channel_area_t const *dst, snd_pcm_uframes_t dstOffset,
                                snd_pcm_channel_area_t const *src, snd_pcm_uframes_t srcOffset, snd_pcm_uframes_t size)
  {
    auto &p = *static_cast<Plugin *>(ext->private_data);
    try
    {
      syncControl(p);
      p.bypass        = p.shm->bypass.load(std::memory_order_relaxed) != 0;
      p.status.bypass = p.bypass;
      if (p.avg)
        p.avg->pause(p.shm->hold.load(std::memory_order_relaxed) != 0);  // takes effect at a block boundary
      if (!p.avg)
        snd_pcm_areas_copy(dst, dstOffset, src, srcOffset, ext->channels, size, ext->format);
      else
      {
        std::size_t const blockSize = p.avg->config().blockSize;
        for (snd_pcm_uframes_t done = 0; done < size;)
        {
          std::size_t const frames = std::min<std::size_t>(size - done, blockSize - p.avg->pendingFrames());
          processSegment(p, dst, dstOffset + done, src, srcOffset + done, frames);
          done += frames;
        }
        p.status.blocks       = p.avg->blocks();
        p.status.skipped      = p.avg->skipped();
        p.status.position     = p.avg->pendingFrames();
        p.status.paused       = p.avg->paused();
        p.status.pausedBlocks = p.avg->pausedBlocks();
        updateNoise(p);  // O(channels)
        p.status.state = p.status.skipped < p.status.skipBlocks ? State::Skipping
            : p.status.blocks == 0                              ? State::First
                                                                : State::Averaging;
      }
    }
    catch (std::exception const &)  // cannot happen with valid sizes; never let an exception reach ALSA
    {
      p.avg.reset();
      p.status.state = State::Error;
      p.status.error = ShmError::NoMemory;
      snd_pcm_areas_copy(dst, dstOffset, src, srcOffset, ext->channels, size, ext->format);
    }
    p.shm->writeStatus(p.status);
    p.shm->frames.fetch_add(static_cast<std::uint32_t>(size), std::memory_order_relaxed);
    return static_cast<snd_pcm_sframes_t>(size);
  }

  // called at prepare: stream (re)start, also after an xrun
  int tdaInit(snd_pcm_extplug_t *ext)
  {
    auto &p = *static_cast<Plugin *>(ext->private_data);
    if (ext->format != ext->slave_format)
    {
      SNDERR("tda: client and slave format differ");
      return -EINVAL;
    }
    p.bits            = formatBits(ext->format);
    p.restart         = true;  // the block alignment is lost: start over
    p.status.format   = static_cast<std::uint32_t>(ext->format);
    p.status.channels = ext->channels;
    p.status.rate     = ext->rate;
    p.status.capture  = ext->stream == SND_PCM_STREAM_CAPTURE;
    return 0;
  }

  int tdaClose(snd_pcm_extplug_t *ext)
  {
    auto *p = static_cast<Plugin *>(ext->private_data);
    if (p->shm)
    {
      tda::shm::Status s = p->status;
      s.state            = State::Idle;  // stream closed
      p->shm->writeStatus(s);
    }
    tda::shm::close(p->shm);
    delete p;
    return 0;
  }

  snd_pcm_extplug_callback_t const tdaCallback = []
  {
    snd_pcm_extplug_callback_t cb {};
    cb.transfer = tdaTransfer;
    cb.close    = tdaClose;
    cb.init     = tdaInit;
    return cb;
  }();
}

extern "C"
{
  SND_PCM_PLUGIN_DEFINE_FUNC(tda)
  {
    snd_config_iterator_t i, next;
    snd_config_t         *slave   = nullptr;
    char const           *shmName = "default";

    snd_config_for_each(i, next, conf)
    {
      snd_config_t *n = snd_config_iterator_entry(i);
      char const   *id;
      if (snd_config_get_id(n, &id) < 0)
        continue;
      if (std::strcmp(id, "comment") == 0 || std::strcmp(id, "type") == 0 || std::strcmp(id, "hint") == 0)
        continue;
      if (std::strcmp(id, "slave") == 0)
      {
        slave = n;
        continue;
      }
      if (std::strcmp(id, "name") == 0)
      {
        if (snd_config_get_string(n, &shmName) < 0)
        {
          SNDERR("tda: 'name' must be a string");
          return -EINVAL;
        }
        continue;
      }
      SNDERR("tda: unknown field %s", id);
      return -EINVAL;
    }
    if (!slave)
    {
      SNDERR("tda: no slave defined");
      return -EINVAL;
    }

    auto *p = new (std::nothrow) Plugin;
    if (!p)
      return -ENOMEM;
    p->shm = tda::shm::open(shmName);
    if (!p->shm)
    {
      int const err = -errno;
      SNDERR("tda: cannot map shared memory for '%s': %s", shmName, std::strerror(errno));
      delete p;
      return err;
    }

    p->ext.version      = SND_PCM_EXTPLUG_VERSION;
    p->ext.name         = "Time-domain averaging plugin";
    p->ext.callback     = &tdaCallback;
    p->ext.private_data = p;

    int err = snd_pcm_extplug_create(&p->ext, name, root, slave, stream, mode);
    if (err < 0)
    {
      tda::shm::close(p->shm);
      delete p;
      return err;
    }

    snd_pcm_extplug_set_param_list(&p->ext, SND_PCM_EXTPLUG_HW_FORMAT, std::size(kFormats), kFormats);
    snd_pcm_extplug_set_slave_param_list(&p->ext, SND_PCM_EXTPLUG_HW_FORMAT, std::size(kFormats), kFormats);
    snd_pcm_extplug_set_param_link(&p->ext, SND_PCM_EXTPLUG_HW_FORMAT, 1);

    *pcmp = p->ext.pcm;
    return 0;
  }

  SND_PCM_PLUGIN_SYMBOL(tda);
}
