// Checks the convolver against a naive O(n*m) reference, for single blocks and for whole
// streams in all three execution modes (single thread, block-parallel, recursion-parallel).

#include "convolver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  int failures = 0;

  void check(bool ok, std::string const &what)
  {
    if (!ok)
    {
      ++failures;
      std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
  }

  std::vector<double> naive(std::span<double const> a, std::span<double const> b)
  {
    std::vector<double> r(a.size() + b.size() - 1, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i)
      for (std::size_t j = 0; j < b.size(); ++j)
        r[i + j] += a[i] * b[j];
    return r;
  }

  std::vector<double> randomValues(std::size_t n, std::mt19937_64 &rng)
  {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double>                    v(n);
    std::ranges::generate(v, [&]
                          { return dist(rng); });
    return v;
  }

  double maxError(std::span<double const> x, std::span<double const> y)
  {
    double e = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
      e = std::max(e, std::abs(x[i] - y[i]));
    return e;
  }

  std::vector<double> stream(std::span<double const> signal, std::span<double const> kernel, unsigned threads,
                             conv::StreamPlan *planOut = nullptr)
  {
    conv::StreamPlan const plan = conv::planStream(signal.size(), kernel.size(), threads);
    if (planOut)
      *planOut = plan;
    std::vector<double> out;
    std::size_t         pos = 0;
    conv::convolveStream(
        plan,
        [&](std::span<double> buf)
        {
          std::size_t const n = std::min(buf.size(), signal.size() - pos);
          std::copy_n(signal.begin() + pos, n, buf.begin());
          pos += n;
          return n;
        },
        kernel,
        [&](std::span<double const> buf)
        {
          out.insert(out.end(), buf.begin(), buf.end());
          return buf.size();
        });
    return out;
  }

  void testPartition()
  {
    for (std::size_t n = 1; n < 5000; ++n)
    {
      conv::Partition const p = conv::choosePartition(n);
      check(p.size() >= n && p.atom <= conv::kMaxAtom && (p.nesting == 0 || p.atom > conv::kMaxAtom / 2),
            "choosePartition(" + std::to_string(n) + ")");
    }
  }

  void testBlocks(std::mt19937_64 &rng)
  {
    for (std::size_t n : { 1u, 2u, 3u, 7u, 16u, 31u, 32u, 33u, 64u, 100u, 257u, 1000u, 3001u })
    {
      conv::Partition const p = conv::choosePartition(n);
      std::size_t const     L = p.size();
      auto const            a = randomValues(L, rng);
      auto const            b = randomValues(L, rng);
      std::vector<double>   r(2 * L), scratch(conv::blockScratchSize(p));
      conv::convolveBlock(p, a.data(), b.data(), r.data(), scratch.data());
      auto const ref = naive(a, b);
      check(maxError(std::span(r).first(ref.size()), ref) < 1e-10 * static_cast<double>(L) && r.back() == 0.0,
            "convolveBlock size " + std::to_string(L));
    }
  }

  void testStreams(std::mt19937_64 &rng)
  {
    struct Case
    {
      std::size_t signal, kernel;
    };
    for (auto const [ns, nk] : { Case { 1, 1 }, Case { 5, 1 }, Case { 3, 2 }, Case { 2, 2 }, Case { 100, 33 },
                                 Case { 1000, 37 }, Case { 5000, 300 }, Case { 20000, 100 }, Case { 3000, 2999 },
                                 Case { 4096, 2048 } })
    {
      auto const signal = randomValues(ns, rng);
      auto const kernel = randomValues(nk, rng);
      auto const ref    = naive(signal, kernel);

      std::vector<double> single;
      for (unsigned threads : { 1u, 4u, 12u })
      {
        conv::StreamPlan  plan;
        auto const        out  = stream(signal, kernel, threads, &plan);
        std::string const name = "stream " + std::to_string(ns) + " x " + std::to_string(nk) + ", " + std::to_string(threads)
            + " threads" + (plan.recursionDepth ? " (recursion-parallel)" : plan.threads > 1 ? " (block-parallel)"
                                                                                             : "");
        check(out.size() == ref.size() && maxError(out, ref) < 1e-10 * static_cast<double>(nk), name);
        if (threads == 1)
          single = out;
        else
          check(out == single, name + ": not bit-identical to single thread");
      }
    }
  }

  void testShortRead()
  {
    conv::StreamPlan const plan = conv::planStream(100, 10, 1);
    std::vector<double>    k(10, 1.0);
    bool                   threw = false;
    try
    {
      conv::convolveStream(
          plan, [](std::span<double> buf)
          { return buf.size() / 2; }, k,
          [](std::span<double const> buf)
          { return buf.size(); });
    }
    catch (std::runtime_error const &)
    {
      threw = true;
    }
    check(threw, "short read must throw");
  }
}

int main()
{
  std::mt19937_64 rng(12345);
  testPartition();
  testBlocks(rng);
  testStreams(rng);
  testShortRead();
  if (failures == 0)
    std::puts("all convolver tests passed");
  return failures == 0 ? 0 : 1;
}
