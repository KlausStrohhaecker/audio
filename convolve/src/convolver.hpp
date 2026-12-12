#pragma once

// Time-domain linear convolution with O(n^log2(3)) complexity (Karatsuba/Knuth splitting),
// streamed in partitions (overlap-add), parallelized over blocks or over the recursion.
//
// Sample types: double, or the unsigned integers std::uint64_t and u128 for exact integer convolution.
// Karatsuba needs only +, - and *, so with unsigned integers everything is computed modulo 2^64 or 2^128:
// intermediate values may wrap around, but every result value is exact modulo 2^bits. Read as two's
// complement, a result is therefore exact whenever its true value fits the signed range of the type.

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace conv
{
  __extension__ using u128 = unsigned __int128;
  __extension__ using i128 = __int128;

  template <class T>
  concept Sample = std::same_as<T, double> || std::same_as<T, std::uint64_t> || std::same_as<T, u128>;

  // largest block that is multiplied directly (brute force) at the bottom of the recursion
  template <class T>
  inline constexpr std::size_t kMaxAtomFor = 64;

  // tuned on an i7-9850H (AVX2): AVX2 has no 64-bit vector multiply, and 128-bit products take 3 scalar multiplies
  template <>
  inline constexpr std::size_t kMaxAtomFor<std::uint64_t> = 32;
  template <>
  inline constexpr std::size_t kMaxAtomFor<u128> = 8;

  inline constexpr std::size_t kMaxAtom = kMaxAtomFor<double>;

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
  Partition choosePartition(std::size_t minSize, std::size_t maxAtom = kMaxAtom) noexcept;

  // number of scratch values convolveBlock() needs
  constexpr std::size_t blockScratchSize(Partition p) noexcept
  {
    return 2 * p.size();
  }

  // Linear convolution of a and b, both of length p.size().
  // result must hold 2 * p.size() values (the last one is zero by definition).
  template <Sample T>
  void convolveBlock(Partition p, T const *a, T const *b, T *result, T *scratch) noexcept;

  // How a whole signal is going to be processed.
  // Sizes are in frames. Channels: output channel c is signal channel c (or 0 if the signal is mono)
  // convolved with kernel channel c (or 0 if the kernel is mono).
  struct StreamPlan
  {
    std::size_t signalSize     = 0;
    std::size_t kernelSize     = 0;
    unsigned    signalChannels = 1;
    unsigned    kernelChannels = 1;
    unsigned    outputChannels = 1;
    Partition   partition      = {};
    std::size_t blocks         = 0;  // number of partitions the signal is split into
    std::size_t batch          = 1;  // blocks read, convolved and written in one go
    unsigned    threads        = 1;  // worker threads used
    unsigned    recursionDepth = 0;  // >0: blocks are processed one by one, with parallel recursion levels
    std::size_t valueBytes     = 8;  // sizeof of the sample type the plan was made for

    constexpr std::size_t outputSize() const noexcept
    {
      return signalSize + kernelSize - 1;
    }
    std::size_t bufferBytes() const noexcept;
  };

  // threads == 0 means: use all hardware threads.
  // Channel counts must be equal, or one of them must be 1 (throws std::invalid_argument otherwise).
  // The plan depends on the sample type (base-case size, memory).
  template <Sample T = double>
  StreamPlan planStream(std::size_t signalSize, std::size_t kernelSize, unsigned threads,
                        unsigned signalChannels = 1, unsigned kernelChannels = 1);

  // buffers are interleaved, of signalChannels (read) or outputChannels (write) channels
  template <class T>
  using ReadFnT = std::function<std::size_t(std::span<T> interleaved)>;  // returns # of frames read
  template <class T>
  using WriteFnT   = std::function<std::size_t(std::span<T const> interleaved)>;  // returns # of frames written
  using ReadFn     = ReadFnT<double>;
  using WriteFn    = WriteFnT<double>;
  using ProgressFn = std::function<void(std::size_t blocksDone, std::size_t blocksTotal)>;

  // Convolves a streamed signal of plan.signalSize frames with an in-memory kernel of plan.kernelSize frames
  // (one span per kernel channel), writing plan.outputSize() frames. Throws std::runtime_error on short reads or writes.
  template <Sample T>
  void convolveStream(StreamPlan const &plan, ReadFnT<T> const &readSignal, std::span<std::span<T const> const> kernel,
                      WriteFnT<T> const &write, ProgressFn const &progress = {});

  // double versions (no explicit template argument needed)

  void convolveStream(StreamPlan const &plan, ReadFn const &readSignal, std::span<std::span<double const> const> kernel,
                      WriteFn const &write, ProgressFn const &progress = {});

  // single-channel kernel
  void convolveStream(StreamPlan const &plan, ReadFn const &readSignal, std::span<double const> kernel,
                      WriteFn const &write, ProgressFn const &progress = {});
}
