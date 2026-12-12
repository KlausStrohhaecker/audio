#include "convolver.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

// Algorithm source: https://www.musicdsp.org/en/latest/Filters/66-time-domain-convolution-with-o-n-log2-3.html

namespace conv
{
  namespace
  {
    using DirectFn = void (*)(double *r, double const *a, double const *b) noexcept;

    // Brute-force product of two N-value blocks into 2N values. N is a compile-time constant,
    // so the loops are fully unrolled and vectorized; summation order is a[0], a[1], ...
    template <std::size_t N>
    void mulDirect(double *r, double const *a, double const *b) noexcept
    {
      std::array<double, 2 * N> acc {};
      for (std::size_t i = 0; i < N; ++i)
      {
        double const ai = a[i];
        for (std::size_t j = 0; j < N; ++j)
          acc[i + j] += ai * b[j];
      }
      std::copy(acc.begin(), acc.end(), r);
    }

    template <std::size_t... I>
    constexpr auto makeDirectTable(std::index_sequence<I...>) noexcept
    {
      return std::array<DirectFn, sizeof...(I)> { &mulDirect<I + 1>... };
    }

    constexpr auto kDirect = makeDirectTable(std::make_index_sequence<kMaxAtom> {});

    struct Recursion
    {
      DirectFn    direct;
      std::size_t atom;

      explicit Recursion(Partition p) noexcept
          : direct(kDirect[p.atom - 1])
          , atom(p.atom)
      {
      }
    };

    // d[0..m) and d[m..2m) receive the differences (a1 - a0) and (b0 - b1)
    inline void differences(double *d, double const *a, double const *b, std::size_t m) noexcept
    {
      for (std::size_t i = 0; i < m; ++i)
        d[i] = a[m + i] - a[i];
      for (std::size_t i = 0; i < m; ++i)
        d[m + i] = b[i] - b[m + i];
    }

    // r holds a0*b0 in [0, w) and a1*b1 in [w, 2w), t holds (a1-a0)*(b0-b1); combine to a*b
    inline void combine(double *r, double const *t, std::size_t m) noexcept
    {
      std::size_t const w = 2 * m;
      for (std::size_t i = 0; i < m; ++i)
      {
        double const s = r[m + i] + r[w + i];
        r[m + i]       = s + r[i] + t[i];
        r[w + i]       = s + r[w + m + i] + t[m + i];
      }
    }

    // r: 2w values, tmp: 2w values scratch
    void karatsuba(Recursion const &rec, double *r, double const *a, double const *b, std::size_t w, double *tmp) noexcept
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
    void karatsubaParallel(Recursion const &rec, double *r, double const *a, double const *b, std::size_t w, unsigned depth)
    {
      if (depth == 0 || w == rec.atom)
      {
        std::vector<double> tmp(2 * w);
        karatsuba(rec, r, a, b, w, tmp.data());
        return;
      }
      std::size_t const   m = w / 2;
      std::vector<double> d(w), t(w);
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

  Partition choosePartition(std::size_t minSize) noexcept
  {
    Partition p { std::max<std::size_t>(minSize, 1), 0 };
    while (p.atom > kMaxAtom)
    {
      p.atom = (p.atom + 1) / 2;
      ++p.nesting;
    }
    return p;
  }

  void convolveBlock(Partition p, double const *a, double const *b, double *result, double *scratch) noexcept
  {
    karatsuba(Recursion(p), result, a, b, p.size(), scratch);
  }

  std::size_t StreamPlan::bufferBytes() const noexcept
  {
    std::size_t const L = partition.size();
    // kernel + batch input + batch result + tail + per-thread scratch
    std::size_t values = L + batch * L + batch * 2 * L + L;
    values += recursionDepth ? 4 * L : threads * blockScratchSize(partition);
    return values * sizeof(double);
  }

  StreamPlan planStream(std::size_t signalSize, std::size_t kernelSize, unsigned threads)
  {
    if (signalSize == 0 || kernelSize == 0)
      throw std::invalid_argument("signal and kernel must not be empty");

    StreamPlan plan;
    plan.signalSize     = signalSize;
    plan.kernelSize     = kernelSize;
    plan.partition      = choosePartition(kernelSize);
    std::size_t const L = plan.partition.size();
    plan.blocks         = (signalSize + L - 1) / L;

    if (threads == 0)
      threads = std::max(1u, std::thread::hardware_concurrency());

    if (threads == 1)
      return plan;

    if (plan.blocks >= 2 * threads)
    {
      // enough blocks: give every thread whole blocks, several per batch to balance the load
      std::size_t const perBlock = 3 * L * sizeof(double);
      plan.batch                 = std::clamp<std::size_t>(kMaxBatchBytes / perBlock, threads, 4 * threads);
      plan.batch                 = std::min(plan.batch, plan.blocks);
      plan.threads               = threads;
      return plan;
    }

    // few large blocks: parallelize the top recursion levels (3^depth concurrent sub-products)
    std::size_t tasks = 1;
    while (plan.recursionDepth < plan.partition.nesting && tasks < threads)
    {
      ++plan.recursionDepth;
      tasks *= 3;
    }
    plan.threads = plan.recursionDepth ? static_cast<unsigned>(std::min<std::size_t>(tasks, threads)) : 1;
    return plan;
  }

  void convolveStream(StreamPlan const &plan, ReadFn const &readSignal, std::span<double const> kernel,
                      WriteFn const &write, ProgressFn const &progress)
  {
    if (kernel.size() != plan.kernelSize)
      throw std::invalid_argument("kernel size does not match the plan");

    Recursion const   rec(plan.partition);
    std::size_t const L       = plan.partition.size();
    std::size_t const tailLen = plan.kernelSize - 1;  // tail is one sample shorter than the kernel

    std::vector<double> k(L, 0.0);
    std::ranges::copy(kernel, k.begin());

    std::vector<double>              in(plan.batch * L);
    std::vector<double>              res(plan.batch * 2 * L);
    std::vector<double>              tail(tailLen, 0.0);
    std::vector<std::vector<double>> scratch(plan.recursionDepth ? 0 : plan.threads,
                                             std::vector<double>(blockScratchSize(plan.partition)));

    std::size_t remaining = plan.signalSize;
    std::size_t done      = 0;
    while (remaining > 0)
    {
      // read a batch of blocks, zero-padding the last one
      std::size_t const nb   = std::min(plan.batch, (remaining + L - 1) / L);
      std::size_t const want = std::min(remaining, nb * L);
      if (readSignal(std::span(in.data(), want)) != want)
        throw std::runtime_error("Unexpected end of signal");
      std::fill(in.begin() + want, in.begin() + nb * L, 0.0);

      // convolve all blocks of the batch
      auto const block = [&](std::size_t i, double *scr)
      { karatsuba(rec, &res[i * 2 * L], &in[i * L], k.data(), L, scr); };
      if (plan.recursionDepth)
        for (std::size_t i = 0; i < nb; ++i)
          karatsubaParallel(rec, &res[i * 2 * L], &in[i * L], k.data(), L, plan.recursionDepth);
      else if (plan.threads > 1 && nb > 1)
      {
        std::atomic<std::size_t>  next { 0 };
        std::vector<std::jthread> workers;
        for (unsigned t = 0; t < std::min<std::size_t>(plan.threads, nb); ++t)
          workers.emplace_back([&, t]
                               {
            for (std::size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < nb;)
              block(i, scratch[t].data()); });
      }  // workers join here
      else
        for (std::size_t i = 0; i < nb; ++i)
          block(i, scratch[0].data());

      // overlap-add and write out, in order
      for (std::size_t i = 0; i < nb; ++i)
      {
        double *const     out   = &res[i * 2 * L];
        std::size_t const elems = std::min(remaining, L);
        for (std::size_t j = 0; j < tailLen; ++j)
          out[j] += tail[j];

        if (write(std::span<double const>(out, elems)) != elems)
          throw std::runtime_error("Output write error");
        remaining -= elems;

        if (remaining > 0)
          std::copy(out + L, out + L + tailLen, tail.begin());  // 2nd half holds the new tail
        else if (write(std::span<double const>(out + elems, tailLen)) != tailLen)
          throw std::runtime_error("Output write error");

        if (progress)
          progress(++done, plan.blocks);
      }
    }
  }
}
