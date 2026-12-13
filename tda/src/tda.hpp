#pragma once

// Time-domain averaging: sample-wise average of consecutive blocks of a periodic multichannel signal.
//
// Integer input (inputBits 1..32, samples as signed values in [-2^(bits-1), 2^(bits-1)), e.g. from
// audio::decodeInt) is summed exactly in 128-bit integer arithmetic. The average is rounded only once:
// to the requested integer word size, or correctly rounded to float/double (to nearest, ties to even).
// Float input (inputBits 0, full scale +-1) uses compensated (Neumaier) summation.
//
// The averager does no file I/O: feed it interleaved frames in chunks of any length. Frames of initial
// skipped blocks are discarded. Every frame is accumulated as it is added, so the work per frame is
// constant (no burst when a block completes) and noise() is O(channels): suitable for real-time streams.
// The average at a position covers every frame added at that position: blocks() complete blocks, plus
// the current incomplete block for positions before pendingFrames(). To average complete blocks only,
// add only complete blocks.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace tda
{
  __extension__ using i128 = __int128;

  struct Config
  {
    std::size_t   blockSize  = 0;  // frames per block, > 0
    unsigned      channels   = 1;  // > 0
    unsigned      inputBits  = 0;  // integer input word size 1..32, 0: float input
    std::uint64_t skipBlocks = 0;  // initial blocks to discard
  };

  // per-channel estimate from the block-to-block deviations; powers, full scale = 1.
  // Assumes noise uncorrelated between blocks and a signal exactly periodic with the block size.
  struct NoiseEstimate
  {
    double inputNoise;     // noise power per sample of the input
    double residualNoise;  // inputNoise / blocks: noise power left in the average
    double signal;         // power of the averaged block minus the residual noise (>= 0)
  };

  class Averager
  {
   public:
    // throws std::invalid_argument (bad configuration, or blockSize * channels not addressable),
    // std::bad_alloc / std::length_error (not enough memory)
    explicit Averager(Config const &config);

    Config const &config() const noexcept
    {
      return config_;
    }
    bool exact() const noexcept
    {
      return config_.inputBits != 0;
    }

    // starts over (no blocks, no frames pending, not paused), keeping the configuration and the memory
    void reset() noexcept;

    // add interleaved frames (size a multiple of channels); integer version for integer input only,
    // float version for float input only (std::logic_error otherwise)
    void add(std::span<std::int64_t const> interleaved);
    void add(std::span<double const> interleaved);

    std::uint64_t blocks() const noexcept  // # of complete blocks averaged so far
    {
      return blocks_;
    }
    std::uint64_t skipped() const noexcept  // # of blocks discarded so far
    {
      return skipped_;
    }
    std::uint64_t pausedBlocks() const noexcept  // # of blocks discarded while paused
    {
      return pausedBlocks_;
    }

    // Pausing: while paused, added frames only advance the position; they are not averaged. A pause
    // request takes effect at the next block boundary (the current block is still completed), and so
    // does a resume (the rest of the current block is discarded), so the block alignment and the
    // per-position counts stay consistent. At a block boundary (pendingFrames() == 0) it applies at once.
    void pause(bool on) noexcept;
    bool pauseRequested() const noexcept
    {
      return pauseRequested_;
    }
    bool paused() const noexcept  // the current block is discarded because of a pause
    {
      return !active_ && !skipping();
    }

    std::size_t pendingFrames() const noexcept  // frames of the incomplete block (also while skipping):
                                                // the position in the block of the next frame added
    {
      return pos_ / config_.channels;
    }

    // The average block, interleaved: value index = frame * channels + channel. Writes the values
    // [first, first + out.size()), so a part of the block can be computed (first + out.size() must not
    // exceed blockSize * channels). Need blocks() > 0 (std::logic_error). A position averages count
    // values: blocks(), plus one before pendingFrames() (see above).
    // Integer input: exact sum rounded once; average(int64) gives the value scaled to outBits (1..32),
    // i.e. sum * 2^(outBits - inputBits) / count rounded to an integer, not clipped to the word range.
    // Float input: average(int64) is not available.
    void average(std::span<std::int64_t> out, unsigned outBits, std::size_t first = 0) const;
    void average(std::span<double> out, std::size_t first = 0) const;  // full scale +-1
    void average(std::span<float> out, std::size_t first = 0) const;

    // per channel; empty with fewer than 2 complete blocks. With an incomplete block, its frames count as
    // well (noise from all deviations, residual noise for the mean count per position).
    std::vector<NoiseEstimate> noise() const;

    // noise reduction in dB of averaging n blocks of uncorrelated noise: 10 * log10(n)
    static double noiseReductionDb(std::uint64_t n) noexcept;

   private:
    struct Compensated  // Neumaier sum
    {
      double sum = 0, comp = 0;

      void   add(double x) noexcept;
      double value() const noexcept
      {
        return sum + comp;
      }
    };

    template <class T>
    void addSamples(std::span<T const> interleaved);
    template <class T>
    void accumulate(T const *src, std::size_t count) noexcept;  // within one active block
    void startBlock() noexcept                                  // decides whether the next block is averaged
    {
      active_ = !skipping() && !pauseRequested_;
    }
    bool skipping() const noexcept
    {
      return skipped_ < config_.skipBlocks;
    }
    std::uint64_t count(std::size_t i) const noexcept  // values averaged at value index i
    {
      return blocks_ + (i < pos_ && active_ ? 1 : 0);
    }
    void checkAverage(std::size_t first, std::size_t size) const;
    template <class T>
    void averageFloat(std::span<T> out, std::size_t first) const;

    Config        config_;
    std::size_t   n_;           // values per block
    std::size_t   pos_    = 0;  // values of the incomplete block
    std::uint64_t blocks_ = 0, skipped_ = 0, pausedBlocks_ = 0;
    bool          pauseRequested_ = false;
    bool          active_;  // the current block is being averaged (not skipped, not paused)

    // Per position, not initialized: the first block of a run writes them instead of adding (so
    // neither the allocation nor reset() has to touch the whole block at once).
    std::unique_ptr<i128[]>   sumInt_;      // integer input: exact sums
    std::unique_ptr<double[]> sum_, comp_;  // float input: Neumaier sums
    std::unique_ptr<double[]> mean_, m2_;   // Welford statistics (full scale units)

    std::vector<Compensated> m2Total_, ms2Total_;  // per channel: sum of m2_, sum of mean_^2
  };
}
