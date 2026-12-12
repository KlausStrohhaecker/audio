#pragma once

// Time-domain linear convolution with O(n^log2(3)) complexity (Karatsuba/Knuth splitting),
// streamed in partitions (overlap-add), parallelized over blocks or over the recursion.

#include <cstddef>
#include <functional>
#include <span>

namespace conv
{
  // largest block that is multiplied directly (brute force) at the bottom of the recursion
  inline constexpr std::size_t kMaxAtom = 64;

  // A partition size has the form atom * 2^nesting, with atom <= kMaxAtom
  struct Partition
  {
    std::size_t atom    = 1;
    unsigned    nesting = 0;

    constexpr std::size_t size() const noexcept
    {
      return atom << nesting;
    }
  };

  // smallest possible partition with size() >= minSize
  Partition choosePartition(std::size_t minSize) noexcept;

  // number of scratch values convolveBlock() needs
  constexpr std::size_t blockScratchSize(Partition p) noexcept
  {
    return 2 * p.size();
  }

  // Linear convolution of a and b, both of length p.size().
  // result must hold 2 * p.size() values (the last one is zero by definition).
  void convolveBlock(Partition p, double const *a, double const *b, double *result, double *scratch) noexcept;

  // How a whole signal is going to be processed
  struct StreamPlan
  {
    std::size_t signalSize     = 0;
    std::size_t kernelSize     = 0;
    Partition   partition      = {};
    std::size_t blocks         = 0;  // number of partitions the signal is split into
    std::size_t batch          = 1;  // blocks read, convolved and written in one go
    unsigned    threads        = 1;  // worker threads used
    unsigned    recursionDepth = 0;  // >0: blocks are processed one by one, with parallel recursion levels

    constexpr std::size_t outputSize() const noexcept
    {
      return signalSize + kernelSize - 1;
    }
    std::size_t bufferBytes() const noexcept;
  };

  // threads == 0 means: use all hardware threads
  StreamPlan planStream(std::size_t signalSize, std::size_t kernelSize, unsigned threads);

  using ReadFn     = std::function<std::size_t(std::span<double> buffer)>;        // returns # of values read
  using WriteFn    = std::function<std::size_t(std::span<double const> buffer)>;  // returns # of values written
  using ProgressFn = std::function<void(std::size_t blocksDone, std::size_t blocksTotal)>;

  // Convolves a streamed signal of plan.signalSize values with an in-memory kernel of plan.kernelSize values,
  // writing plan.outputSize() values. Throws std::runtime_error on short reads or writes.
  void convolveStream(StreamPlan const &plan, ReadFn const &readSignal, std::span<double const> kernel,
                      WriteFn const &write, ProgressFn const &progress = {});
}
