#pragma once

// Text of the noise-estimate table, shared by the tda tool and tda-ctrl.

#include "tda.hpp"

#include <cmath>
#include <format>
#include <span>
#include <string>

namespace tda::report
{
  inline std::string level(double power)  // power in dB, 8 characters
  {
    return power > 0 ? std::format("{:8.2f}", 10 * std::log10(power)) : std::string("    -inf");
  }

  inline std::string ratio(double signal, double noise)  // signal-to-noise ratio in dB
  {
    if (noise <= 0)
      return signal > 0 ? "no noise" : "n/a";
    return signal > 0 ? std::format("{:.2f} dB", 10 * std::log10(signal / noise)) : "-inf dB";
  }

  inline std::string averages(std::uint64_t blocks, std::string_view indent)
  {
    return std::format("{}averages: {} -> noise reduction for uncorrelated noise: {:.2f} dB (amplitude factor 1/{:.3g})\n", indent,
                       blocks, Averager::noiseReductionDb(blocks), std::sqrt(static_cast<double>(blocks)));
  }

  // table of per-channel estimates (levels RMS dBFS), with hints
  inline std::string noiseTable(std::span<NoiseEstimate const> estimates, std::string_view indent)
  {
    std::string t        = std::format("{}estimate, levels RMS dBFS:  input noise  ->  residual noise    signal    SNR in -> out\n", indent);
    bool        noSignal = true, silent = true;
    for (std::size_t c = 0; c < estimates.size(); ++c)
    {
      auto const &e = estimates[c];
      noSignal &= e.signal <= 0;
      silent &= e.signal <= 0 && e.inputNoise <= 0;
      t += std::format("{}  ch {:2}:                   {}   ->   {}      {}   {:>9} -> {}\n", indent, c + 1, level(e.inputNoise),
                       level(e.residualNoise), level(e.signal), ratio(e.signal, e.inputNoise), ratio(e.signal, e.residualNoise));
    }
    if (silent)
      t += std::format("{}the input is digital silence\n", indent);
    else if (noSignal)
      t += std::format("{}no repeating signal found: does the block size match the period of the signal?\n", indent);
    return t;
  }
}
