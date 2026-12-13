#pragma once

// Shared-memory block /dev/shm/alsa-tda-<name> between the ALSA "tda" PCM plugin and tda-ctrl.
//
// Control (written by tda-ctrl, read by the plugin at every transfer):
//   blockSize, skipBlocks: parameters for the next start
//   run:      1 while averaging is wanted
//   startSeq: incremented by every start/reset; a change restarts the averaging with the current parameters
//   bypass:   1: output the input, the averaging continues in the background
//   hold:     1: pause the averaging (from the next block boundary); the output is the frozen average
// Status (written by the plugin, read by tda-ctrl): consistent snapshots through a seqlock (statusSeq).
//
// All fields are lock-free atomics, which work across processes in shared memory.

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tda::shm
{
  inline constexpr std::uint32_t kMagic       = 0x41414454u;  // "TDAA"
  inline constexpr std::uint32_t kVersion     = 2;
  inline constexpr unsigned      kMaxChannels = 8;  // channels with a noise estimate in the status

  enum class State : std::uint32_t
  {
    Idle,       // pass-through, not averaging
    Skipping,   // pass-through, discarding the initial blocks
    First,      // pass-through, collecting the first block
    Averaging,  // averaging (see 'paused' and 'bypass' for what is updated and output)
    Error,      // pass-through; see 'error'
  };

  enum class Error : std::uint32_t
  {
    None,
    NoBlockSize,  // start without a block size
    NoMemory,     // the averager could not be allocated
    TooLarge,     // block size * channels beyond the address space (32-bit systems)
    Format,       // sample format not supported
  };

  struct Status  // one consistent snapshot
  {
    State         state;
    Error         error;
    std::uint32_t format;  // snd_pcm_format_t of the stream
    std::uint32_t channels, rate;
    std::uint32_t capture;                // 0: playback stream, 1: capture stream
    std::uint64_t blockSize, skipBlocks;  // in use
    std::uint64_t blocks, skipped, position;
    double        inputNoise[kMaxChannels], residualNoise[kMaxChannels], signal[kMaxChannels];  // powers, FS = 1
    std::uint32_t estimates;                                                                    // # of channels with a noise estimate (0 before 2 blocks)
    std::uint32_t bypass;                                                                       // the output is the input
    std::uint32_t paused;                                                                       // hold is in effect: the current block is not averaged
    std::uint64_t pausedBlocks;                                                                 // blocks not averaged because of hold
  };

  struct Block
  {
    std::atomic<std::uint32_t> magic;
    std::atomic<std::uint32_t> version;

    // control
    std::atomic<std::uint64_t> blockSize;
    std::atomic<std::uint64_t> skipBlocks;
    std::atomic<std::uint32_t> run;
    std::atomic<std::uint32_t> startSeq;
    std::atomic<std::uint32_t> bypass;
    std::atomic<std::uint32_t> hold;

    // status
    std::atomic<std::uint32_t> frames;  // frames processed by the plugin (wraps): stream liveness
    std::atomic<std::uint32_t> statusSeq;
    std::atomic<std::uint32_t> state, error, format, channels, rate, capture, estimates, bypassed, paused;
    std::atomic<std::uint64_t> activeBlockSize, activeSkip, blocks, skipped, position, pausedBlocks;
    std::atomic<double>        inputNoise[kMaxChannels], residualNoise[kMaxChannels], signal[kMaxChannels];

    // added at the end, compatible with version 2 (a block of the older size is grown, zero-filled):
    // the test tone the block size was derived from (tda-ctrl set-blocksize <f>Hz), for the status only.
    // tonePeriod == 0: none. Written by tda-ctrl, tonePeriod last.
    std::atomic<std::uint64_t> tonePeriod, toneCycles;  // the shortest block in which it repeats, and its cycles
    std::atomic<std::uint32_t> toneRate;                // the sample rate: f = toneCycles * toneRate / tonePeriod
    // added later, also compatible: the tone as picked and as asked for, m / 10^toneDecimals Hz (toneUsed 0: not stored)
    std::atomic<std::uint64_t> toneUsed, toneAsked;
    std::atomic<std::uint32_t> toneDecimals;
    // the band searched (set-blocksize ... dev): devValue / 10^devDecimals, in % or (devHz) in Hz
    std::atomic<std::uint64_t> devValue;
    std::atomic<std::uint32_t> devDecimals, devHz;
    std::atomic<std::uint64_t> toneFft;  // the FFT size given with the tone (0: none)

    void writeStatus(Status const &s) noexcept  // single writer: the plugin
    {
      std::uint32_t const seq = statusSeq.load(std::memory_order_relaxed);
      statusSeq.store(seq + 1, std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_release);
      state.store(static_cast<std::uint32_t>(s.state), std::memory_order_relaxed);
      error.store(static_cast<std::uint32_t>(s.error), std::memory_order_relaxed);
      format.store(s.format, std::memory_order_relaxed);
      channels.store(s.channels, std::memory_order_relaxed);
      rate.store(s.rate, std::memory_order_relaxed);
      capture.store(s.capture, std::memory_order_relaxed);
      activeBlockSize.store(s.blockSize, std::memory_order_relaxed);
      activeSkip.store(s.skipBlocks, std::memory_order_relaxed);
      blocks.store(s.blocks, std::memory_order_relaxed);
      skipped.store(s.skipped, std::memory_order_relaxed);
      position.store(s.position, std::memory_order_relaxed);
      estimates.store(s.estimates, std::memory_order_relaxed);
      bypassed.store(s.bypass, std::memory_order_relaxed);
      paused.store(s.paused, std::memory_order_relaxed);
      pausedBlocks.store(s.pausedBlocks, std::memory_order_relaxed);
      for (unsigned c = 0; c < kMaxChannels; ++c)
      {
        inputNoise[c].store(s.inputNoise[c], std::memory_order_relaxed);
        residualNoise[c].store(s.residualNoise[c], std::memory_order_relaxed);
        signal[c].store(s.signal[c], std::memory_order_relaxed);
      }
      statusSeq.store(seq + 2, std::memory_order_release);
    }

    Status readStatus() const noexcept
    {
      Status s {};
      for (;;)
      {
        std::uint32_t const seq = statusSeq.load(std::memory_order_acquire);
        s.state                 = static_cast<State>(state.load(std::memory_order_relaxed));
        s.error                 = static_cast<Error>(error.load(std::memory_order_relaxed));
        s.format                = format.load(std::memory_order_relaxed);
        s.channels              = channels.load(std::memory_order_relaxed);
        s.rate                  = rate.load(std::memory_order_relaxed);
        s.capture               = capture.load(std::memory_order_relaxed);
        s.blockSize             = activeBlockSize.load(std::memory_order_relaxed);
        s.skipBlocks            = activeSkip.load(std::memory_order_relaxed);
        s.blocks                = blocks.load(std::memory_order_relaxed);
        s.skipped               = skipped.load(std::memory_order_relaxed);
        s.position              = position.load(std::memory_order_relaxed);
        s.estimates             = estimates.load(std::memory_order_relaxed);
        s.bypass                = bypassed.load(std::memory_order_relaxed);
        s.paused                = paused.load(std::memory_order_relaxed);
        s.pausedBlocks          = pausedBlocks.load(std::memory_order_relaxed);
        for (unsigned c = 0; c < kMaxChannels; ++c)
        {
          s.inputNoise[c]    = inputNoise[c].load(std::memory_order_relaxed);
          s.residualNoise[c] = residualNoise[c].load(std::memory_order_relaxed);
          s.signal[c]        = signal[c].load(std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!(seq & 1) && statusSeq.load(std::memory_order_relaxed) == seq)
          return s;
      }
    }
  };

  static_assert(std::atomic<std::uint64_t>::is_always_lock_free && std::atomic<double>::is_always_lock_free,
                "shared-memory atomics must be lock-free");

  // Maps (creating if needed) /dev/shm/alsa-tda-<name>. Returns nullptr and sets errno on failure.
  inline Block *open(char const *name) noexcept
  {
    char path[256];
    std::snprintf(path, sizeof(path), "/alsa-tda-%s", name);

    int const fd = shm_open(path, O_RDWR | O_CREAT, 0666);
    if (fd < 0)
      return nullptr;
    fchmod(fd, 0666);  // not restricted by umask: any user's application may use the plugin

    // a block of another layout version is cleared (truncated to zero and regrown)
    std::uint32_t header[2] = {};
    if (pread(fd, header, sizeof(header), 0) == static_cast<ssize_t>(sizeof(header)) && (header[0] != kMagic || header[1] != kVersion))
      if (ftruncate(fd, 0) < 0)
      {
        int const e = errno;
        ::close(fd);
        errno = e;
        return nullptr;
      }

    struct stat st;
    if (fstat(fd, &st) < 0 || (static_cast<std::size_t>(st.st_size) < sizeof(Block) && ftruncate(fd, sizeof(Block)) < 0))
    {
      int const e = errno;
      ::close(fd);
      errno = e;
      return nullptr;
    }

    void *p = mmap(nullptr, sizeof(Block), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED)
      return nullptr;

    auto *b = static_cast<Block *>(p);  // a fresh block is zero-filled: no block size, not running, idle
    if (b->magic.load(std::memory_order_acquire) != kMagic || b->version.load() != kVersion)
    {
      b->version.store(kVersion);
      b->magic.store(kMagic, std::memory_order_release);
    }
    return b;
  }

  inline void close(Block *b) noexcept
  {
    if (b)
      munmap(b, sizeof(Block));
  }
}
