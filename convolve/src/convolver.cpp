#include "convolver.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

// Algorithm source: https://www.musicdsp.org/en/latest/Filters/66-time-domain-convolution-with-o-n-log2-3.html

namespace conv
{
  namespace
  {
    template <class T>
    using DirectFn = void (*)(T *r, T const *a, T const *b) noexcept;

    // Brute-force product of two N-value blocks into 2N values. N is a compile-time constant,
    // so the loops are fully unrolled and vectorized; summation order is a[0], a[1], ...
    // For the unsigned integer types all arithmetic wraps around (mod 2^bits), which is exact
    // as long as the final result fits; see convolver.hpp.
    template <class T, std::size_t N>
    void mulDirect(T *r, T const *a, T const *b) noexcept
    {
      std::array<T, 2 * N> acc {};
      for (std::size_t i = 0; i < N; ++i)
      {
        T const ai = a[i];
        for (std::size_t j = 0; j < N; ++j)
          acc[i + j] += ai * b[j];
      }
      std::copy(acc.begin(), acc.end(), r);
    }

    template <class T, std::size_t... I>
    constexpr auto makeDirectTable(std::index_sequence<I...>) noexcept
    {
      return std::array<DirectFn<T>, sizeof...(I)> { &mulDirect<T, I + 1>... };
    }

    template <class T>
    constexpr auto kDirect = makeDirectTable<T>(std::make_index_sequence<kMaxAtomFor<T>> {});

    template <class T>
    struct Recursion
    {
      DirectFn<T> direct;
      std::size_t atom;

      explicit Recursion(Partition p) noexcept
          : direct(kDirect<T>[p.atom - 1])
          , atom(p.atom)
      {
      }
    };

    // d[0..m) and d[m..2m) receive the differences (a1 - a0) and (b0 - b1)
    template <class T>
    void differences(T *d, T const *a, T const *b, std::size_t m) noexcept
    {
      for (std::size_t i = 0; i < m; ++i)
        d[i] = a[m + i] - a[i];
      for (std::size_t i = 0; i < m; ++i)
        d[m + i] = b[i] - b[m + i];
    }

    // r holds a0*b0 in [0, w) and a1*b1 in [w, 2w), t holds (a1-a0)*(b0-b1); combine to a*b
    template <class T>
    void combine(T *r, T const *t, std::size_t m) noexcept
    {
      std::size_t const w = 2 * m;
      for (std::size_t i = 0; i < m; ++i)
      {
        T const s = r[m + i] + r[w + i];
        r[m + i]  = s + r[i] + t[i];
        r[w + i]  = s + r[w + m + i] + t[m + i];
      }
    }

    // r: 2w values, tmp: 2w values scratch
    template <class T>
    void karatsuba(Recursion<T> const &rec, T *r, T const *a, T const *b, std::size_t w, T *tmp) noexcept
    {
      if (w == rec.atom)
      {
        rec.direct(r, a, b);
        return;
      }
      std::size_t const m = w / 2;
      differences(r, a, b, m);
      karatsuba(rec, tmp, r, r + m, m, tmp + w);
      karatsuba(rec, r, a, b, m, tmp + w);
      karatsuba(rec, r + w, a + m, b + m, m, tmp + w);
      combine(r, tmp, m);
    }

    // Same arithmetic as karatsuba(), but the three sub-products of the top 'depth' levels run concurrently
    template <class T>
    void karatsubaParallel(Recursion<T> const &rec, T *r, T const *a, T const *b, std::size_t w, unsigned depth)
    {
      if (depth == 0 || w == rec.atom)
      {
        std::vector<T> tmp(2 * w);
        karatsuba(rec, r, a, b, w, tmp.data());
        return;
      }
      std::size_t const m = w / 2;
      std::vector<T>    d(w), t(w);
      differences(d.data(), a, b, m);
      {
        std::jthread const t1([&]
                              { karatsubaParallel(rec, t.data(), d.data(), d.data() + m, m, depth - 1); });
        std::jthread const t2([&]
                              { karatsubaParallel(rec, r, a, b, m, depth - 1); });
        karatsubaParallel(rec, r + w, a + m, b + m, m, depth - 1);
      }
      combine(r, t.data(), m);
    }

    constexpr std::size_t kMaxBatchBytes = std::size_t { 256 } << 20;
  }

  Partition choosePartition(std::size_t minSize, std::size_t maxAtom) noexcept
  {
    Partition p { std::max<std::size_t>(minSize, 1), 0 };
    while (p.atom > maxAtom)
    {
      p.atom = (p.atom + 1) / 2;
      ++p.nesting;
    }
    return p;
  }

  template <Sample T>
  void convolveBlock(Partition p, T const *a, T const *b, T *result, T *scratch) noexcept
  {
    karatsuba(Recursion<T>(p), result, a, b, p.size(), scratch);
  }

  std::size_t StreamPlan::bufferBytes() const noexcept
  {
    std::size_t const L = partition.size();
    // kernel + batch input (interleaved and per channel) + batch result + tails + interleaved output
    std::size_t values = kernelChannels * L + batch * L * (2 * signalChannels + 2 * outputChannels) + 2 * outputChannels * L;
    values += recursionDepth ? 4 * L : threads * blockScratchSize(partition);
    return values * valueBytes;
  }

  template <Sample T>
  StreamPlan planStream(std::size_t signalSize, std::size_t kernelSize, unsigned threads, unsigned signalChannels,
                        unsigned kernelChannels)
  {
    if (signalSize == 0 || kernelSize == 0)
      throw std::invalid_argument("signal and kernel must not be empty");
    if (signalChannels == 0 || kernelChannels == 0
        || (signalChannels != kernelChannels && signalChannels != 1 && kernelChannels != 1))
      throw std::invalid_argument("channel counts must be equal, or one of them must be 1");

    StreamPlan plan;
    plan.signalSize     = signalSize;
    plan.kernelSize     = kernelSize;
    plan.signalChannels = signalChannels;
    plan.kernelChannels = kernelChannels;
    plan.outputChannels = std::max(signalChannels, kernelChannels);
    plan.valueBytes     = sizeof(T);
    plan.partition      = choosePartition(kernelSize, kMaxAtomFor<T>);
    std::size_t const L = plan.partition.size();
    plan.blocks         = (signalSize + L - 1) / L;

    if (threads == 0)
      threads = std::max(1u, std::thread::hardware_concurrency());

    if (threads == 1)
      return plan;

    std::size_t const C = plan.outputChannels;
    if (plan.blocks * C >= 2 * threads)
    {
      // enough (block, channel) products: give every thread whole products, several per batch to balance the load
      std::size_t const perBlock = (2 * signalChannels + 2 * C) * L * sizeof(T);
      std::size_t const minBatch = (threads + C - 1) / C;
      plan.batch                 = std::clamp<std::size_t>(kMaxBatchBytes / perBlock, minBatch, 4 * minBatch);
      plan.batch                 = std::min(plan.batch, plan.blocks);
      plan.threads               = threads;
      return plan;
    }

    // few large products: parallelize the top recursion levels (3^depth concurrent sub-products)
    std::size_t tasks = 1;
    while (plan.recursionDepth < plan.partition.nesting && tasks < threads)
    {
      ++plan.recursionDepth;
      tasks *= 3;
    }
    plan.threads = plan.recursionDepth ? static_cast<unsigned>(std::min<std::size_t>(tasks, threads)) : 1;
    return plan;
  }

  template <Sample T>
  void convolveStream(StreamPlan const &plan, ReadFnT<T> const &readSignal, std::span<std::span<T const> const> kernel,
                      WriteFnT<T> const &write, ProgressFn const &progress)
  {
    if (plan.valueBytes != sizeof(T))
      throw std::invalid_argument("plan was made for a different sample type");
    if (kernel.size() != plan.kernelChannels || std::ranges::any_of(kernel, [&](auto k)
                                                                    { return k.size() != plan.kernelSize; }))
      throw std::invalid_argument("kernel does not match the plan");

    Recursion<T> const rec(plan.partition);
    std::size_t const  L       = plan.partition.size();
    std::size_t const  S       = plan.signalChannels;
    std::size_t const  C       = plan.outputChannels;
    std::size_t const  tailLen = plan.kernelSize - 1;  // tail is one sample shorter than the kernel

    // zero-padded kernel channels
    std::vector<T> k(plan.kernelChannels * L, T {});
    for (std::size_t c = 0; c < plan.kernelChannels; ++c)
      std::ranges::copy(kernel[c], k.begin() + c * L);

    std::vector<T>              interleaved(plan.batch * L * std::max(S, C));
    std::vector<T>              in(plan.batch * S * L);       // [block][signal channel][L]
    std::vector<T>              res(plan.batch * C * 2 * L);  // [block][output channel][2L]
    std::vector<T>              tail(C * tailLen, T {});      // [output channel][tailLen]
    std::vector<std::vector<T>> scratch(plan.recursionDepth ? 0 : plan.threads, std::vector<T>(blockScratchSize(plan.partition)));

    // product of block i, output channel c
    auto const product = [&](std::size_t t)
    {
      std::size_t const i = t / C, c = t % C;
      return std::tuple { &res[(i * C + c) * 2 * L], &in[(i * S + (S == 1 ? 0 : c)) * L],
                          &k[(plan.kernelChannels == 1 ? 0 : c) * L] };
    };

    // interleaves 'frames' frames of all output channels, starting at offset 'from' of each channel's result
    auto const writeFrames = [&](std::size_t i, std::size_t from, std::size_t frames)
    {
      for (std::size_t c = 0; c < C; ++c)
      {
        T const *const r = &res[(i * C + c) * 2 * L + from];
        for (std::size_t f = 0; f < frames; ++f)
          interleaved[f * C + c] = r[f];
      }
      if (write(std::span<T const>(interleaved.data(), frames * C)) != frames)
        throw std::runtime_error("Output write error");
    };

    std::size_t remaining = plan.signalSize;
    std::size_t done      = 0;
    while (remaining > 0)
    {
      // read a batch of blocks and split it into zero-padded channel blocks
      std::size_t const nb   = std::min(plan.batch, (remaining + L - 1) / L);
      std::size_t const want = std::min(remaining, nb * L);
      if (readSignal(std::span(interleaved.data(), want * S)) != want)
        throw std::runtime_error("Unexpected end of signal");
      for (std::size_t i = 0; i < nb; ++i)
        for (std::size_t c = 0; c < S; ++c)
        {
          T *const          dst   = &in[(i * S + c) * L];
          std::size_t const valid = std::min(L, want - std::min(want, i * L));
          for (std::size_t f = 0; f < valid; ++f)
            dst[f] = interleaved[(i * L + f) * S + c];
          std::fill(dst + valid, dst + L, T {});
        }

      // convolve all (block, channel) products of the batch
      std::size_t const products = nb * C;
      if (plan.recursionDepth)
        for (std::size_t t = 0; t < products; ++t)
        {
          auto const [r, a, b] = product(t);
          karatsubaParallel(rec, r, a, b, L, plan.recursionDepth);
        }
      else if (plan.threads > 1 && products > 1)
      {
        std::atomic<std::size_t>  next { 0 };
        std::vector<std::jthread> workers;
        for (unsigned w = 0; w < std::min<std::size_t>(plan.threads, products); ++w)
          workers.emplace_back([&, w]
                               {
            for (std::size_t t; (t = next.fetch_add(1, std::memory_order_relaxed)) < products;)
            {
              auto const [r, a, b] = product(t);
              karatsuba(rec, r, a, b, L, scratch[w].data());
            } });
      }  // workers join here
      else
        for (std::size_t t = 0; t < products; ++t)
        {
          auto const [r, a, b] = product(t);
          karatsuba(rec, r, a, b, L, scratch[0].data());
        }

      // overlap-add and write out, in order
      for (std::size_t i = 0; i < nb; ++i)
      {
        std::size_t const elems = std::min(remaining, L);
        for (std::size_t c = 0; c < C; ++c)
        {
          T *const out = &res[(i * C + c) * 2 * L];
          for (std::size_t j = 0; j < tailLen; ++j)
            out[j] += tail[c * tailLen + j];
        }
        writeFrames(i, 0, elems);
        remaining -= elems;

        if (remaining > 0)  // 2nd half holds the new tail
          for (std::size_t c = 0; c < C; ++c)
          {
            T const *const out = &res[(i * C + c) * 2 * L];
            std::copy(out + L, out + L + tailLen, tail.begin() + c * tailLen);
          }
        else
          writeFrames(i, elems, tailLen);

        if (progress)
          progress(++done, plan.blocks);
      }
    }
  }

  void convolveStream(StreamPlan const &plan, ReadFn const &readSignal, std::span<std::span<double const> const> kernel,
                      WriteFn const &write, ProgressFn const &progress)
  {
    convolveStream<double>(plan, readSignal, kernel, write, progress);
  }

  void convolveStream(StreamPlan const &plan, ReadFn const &readSignal, std::span<double const> kernel,
                      WriteFn const &write, ProgressFn const &progress)
  {
    std::array<std::span<double const>, 1> const k { kernel };
    convolveStream<double>(plan, readSignal, k, write, progress);
  }

  // explicit instantiations
#define CONV_INSTANTIATE(T)                                                                                                               \
  template void       convolveBlock<T>(Partition, T const *, T const *, T *, T *) noexcept;                                               \
  template StreamPlan planStream<T>(std::size_t, std::size_t, unsigned, unsigned, unsigned);                                              \
  template void       convolveStream<T>(StreamPlan const &, ReadFnT<T> const &, std::span<std::span<T const> const>, WriteFnT<T> const &, \
                                        ProgressFn const &);
  CONV_INSTANTIATE(double)
  CONV_INSTANTIATE(std::uint64_t)
  CONV_INSTANTIATE(u128)
#undef CONV_INSTANTIATE
}
