# tda: time-domain averaging

`tda` averages a periodic signal over many periods to bring down the noise.
It splits the input file into consecutive blocks of a given length and writes
the sample-wise average of those blocks as a single block to the output file.
Noise that is uncorrelated from block to block drops by 10·log10(N) dB for N
averaged blocks. The repeating signal is kept unchanged.

```
input:  | skip | block 1 | block 2 | block 3 | ... | block N | partial |
                    └─────────┴────┬────┴─────────────┘
                                   ▼  sample-wise average
output:                       | average |
```

The block size must match the period of the signal, or a whole multiple of it,
exactly to the sample. A typical use is a measurement where a test signal is
played back in a loop and recorded with the playback and recording sample
clocks locked together.

- **Integer inputs are averaged exactly.** The sums are kept in 128-bit integers,
  and the average is rounded only once, to the nearest value with ties going
  to the even one. This holds for any output format: an integer of the same
  or a different bit depth, or f32 or f64 (rounded once to that format, not
  through double first).
- **Float inputs** are summed with Neumaier compensated summation.
- Each channel is averaged on its own. Initial blocks can be skipped, for
  example while a system settles. A partial block at the end is ignored.

The project has two parts:

| Part | Files | What it does |
|---|---|---|
| `tda_core` library | `src/tda.hpp`, `src/tda.cpp` | the averaging itself, no file I/O |
| `tda` program | `src/main.cpp` | options, file reading and writing, report |
| ALSA plugin and `tda-ctrl` | `alsa/` | averaging on a live capture or playback stream, see [alsa/README.md](alsa/README.md) |

File reading and writing come from the `convolve` project
(`../convolve/src/audio_file.cpp`), so both tools support the same file types.

## Build

Requirements: CMake 3.20 or newer and a C++23 compiler (GCC 13 or newer, or Clang 17 or newer).

```bash
cmake -S tda -B tda/build
cmake --build tda/build
```

This builds `tda/build/tda`, the unit test `tda/build/tda_test`, and the ALSA
plugin with its control app `tda-ctrl` (installation and use:
[alsa/README.md](alsa/README.md)). Run the test with:

```bash
tda/build/tda_test
```

CMake options:

| Option | Default | Meaning |
|---|---|---|
| `TDA_NATIVE` | `ON` | optimize for the build machine's CPU (`-march=native`) |
| `TDA_TESTS` | `ON` | build the unit test |
| `TDA_ALSA` | `ON` | build the ALSA plugin and `tda-ctrl` (needs `libasound2-dev`) |

## Usage

```
tda  [options]  -b <frames>  [-t type] <input>  [-t type] <output>
```

| Option | Meaning |
|---|---|
| `-b <n>` | block size in frames, > 0 (required); multipliers allowed, see below |
| `-b <f>Hz` | block size from a test-tone frequency, e.g. `1000.5Hz`: the shortest block in which that tone repeats exactly |
| `-d <band>` | with `-b <f>Hz`: the band for the hint naming a nearby tone with a shorter block, for the next recording: a percentage (default `1`; e.g. `0.5`, `2%`) or a frequency (`0.5Hz`); `0` turns the hint off. The average always uses `<f>` itself |
| `-f <n>` | FFT size: `-b` is then the signal period, and the block becomes the smallest whole number of periods covering an FFT of `<n>` (best for spectrum analysis, see below), e.g. `-b 96 -f 32ki` gives 32832 |
| `-k <n>` | number of initial blocks to skip (default 0) |
| `-q` | quiet operation |
| `-e <enc>` | sample encoding of WAV output: `u8 s16 s24 s32 f32 f64` (default: the input's integer encoding for integer input, else `f32`) |
| `-r <Hz>` | sample rate written to WAV output (default: from a WAV input, else 48000) |
| `-t <type>` | file type of the file name that follows |

The block size takes a multiplier suffix. Binary multipliers make the common
2^N sizes short, decimal ones suit sample-rate-based lengths:

| Suffix | Factor | Example |
|---|---|---|
| `ki` or `Ki` | 2^10 = 1024 | `32ki` = 32768, `64ki` = 65536 |
| `Mi` | 2^20 = 1048576 | `1Mi` = 1048576, `1.5Mi` = 1572864 |
| `Gi` | 2^30 | `2Gi` = 2147483648 |
| `k` or `K` | 10^3 | `48k` = 48000, `2.5k` = 2500 |
| `M` | 10^6 | `1.2M` = 1200000 |
| `G` | 10^9 | |

A fraction is allowed as long as the result is a whole number of frames:
`0.5ki` = 512 works, but `0.3ki` (307.2) is refused.

With the suffix `Hz`, `-b` gives a test-tone frequency, as entered in the
signal generator, and the block becomes the shortest one in which that tone
repeats exactly at the sample rate: `-b 1000.5Hz` at 96 kHz is 64000 frames
(667 cycles). A frequency with two decimals can need a long block, up to 100
seconds (`1000.37Hz`). Unlike `tda-ctrl set-blocksize`, `tda` does not
look for a nearby frequency with a shorter block: the recording already
holds the tone that was played, and only its own frequency fits. It does
name it as a hint for the next recording, though, as `tda-ctrl` would pick it
(same decimals, within ±1 % or the band given with `-d`, with `-f` closest
to the FFT size):

```
 tone: 1000.20 Hz: 1667 cycle(s) per block
 hint: for the next recording, 1000.00 Hz (-0.02 %, best with dev 1 %) would need a block of only 32832 frames: -b 1000.00Hz -f 32768
``` The report then shows a `tone:` line, as `tda-ctrl status` does:
`tone: 1000.5 Hz: 667 cycle(s) per block`.

With `-f`, `-b` gives the signal period and `tda` picks the block: the
smallest whole number of periods that is at least the FFT size. Analysing
the averaged block with that FFT then shows residual noise as a smooth floor
rather than as lines (see the plugin guide, "The averaged output in a
spectrum"). `-b 96 -f 32ki` gives 342 periods = 32832 frames.

The file type comes from `-t`, else from the WAV header, else from the file
extension. If none of these gives a type, f8 is assumed.

| Type | Format |
|---|---|
| `wav` | WAV/RF64: PCM u8 s16 s24 s32, float f32 f64, any channel count |
| `s1 s8 sb`, `s2 s16 sw`, `s3 s24`, `s4 s32 sl` | headerless signed integer, 8/16/24/32 bit |
| `u1 u8 ub`, `u2 u16 uw`, `u3 u24`, `u4 u32` | headerless unsigned integer, 8/16/24/32 bit |
| `f4 f32`, `f8 f64 dbl` | headerless float, 32/64 bit |

Headerless files are little-endian. Input files without a header are read as
mono; a multichannel output is written interleaved.

### Examples

Average a 24-bit WAV recording of a test signal with a period of 65536 samples,
skipping the first two periods. The output is 24-bit WAV:

```bash
tda -b 64ki -k 2 recording.wav average.wav
```

The same, with the exact average rounded once to 32-bit float:

```bash
tda -b 64ki -k 2 -e f32 recording.wav average.wav
```

A headerless 16-bit input file and a 64-bit float output file:

```bash
tda -b 997 capture.s16 average.f64
```

### Report

```
 -- tda (time-domain averaging) V1.0 --
 input:  in.s16: raw s16, 1 ch, 42994 frames
 output: out.wav: WAV s16, 1 ch, 48000 Hz, 997 frames (0.02 s)
 block size 997 frames (20.77 ms, 48.144433299899696 Hz), 3 block(s) skipped, 40 averaged, 123 trailing frame(s) ignored
 exact integer summation, single rounding to the output encoding
 averages: 40 -> noise reduction for uncorrelated noise: 16.02 dB (amplitude factor 1/6.32)
 estimate, levels RMS dBFS:  input noise  ->  residual noise    signal    SNR in -> out
   ch  1:                     -34.04   ->     -50.06         -9.03     25.01 -> 41.03 dB
 (assumes noise uncorrelated between blocks and a signal exactly periodic with the block size)
 output peak: 16600 LSB
 done in 0.00sec
```

- **averages**: the number of blocks averaged, N, and the theoretical noise
  reduction of 10·log10(N) dB, which divides the noise amplitude by √N.
- **input noise**: estimated for each channel from how much every sample
  position varies from block to block (the variance across blocks, pooled over
  the block).
- **residual noise**: the input noise divided by N, the noise left in the
  average.
- **signal**: the power of the averaged block minus the residual noise.
- **SNR in -> out**: the signal-to-noise ratio of one block and of the average.

The estimate needs at least 2 blocks. If no repeating signal is found, `tda`
asks whether the block size matches the period: a wrong block size makes the
signal look like noise.

The exit status is 0 on success and 3 on errors.

## Using the library

`tda::Averager` takes samples in chunks of any length, so it also works on
streams that never touch a file. Link against `tda_core` and include `tda.hpp`.

Every sample is added to the sums and the noise statistics as it arrives. The
work per sample is constant: completing a block causes no extra work, and
`noise()` only reads running per-channel totals. Construction only reserves
the memory, and `reset()` clears nothing: the first block after it overwrites
the old values. That makes it usable in a real-time audio callback with any
block size. Memory: 32 bytes per sample of a block.

The average at a position covers every value added at that position: the
complete blocks, plus the incomplete block for positions before
`pendingFrames()`. To average complete blocks only, as the `tda` tool does, add
only complete blocks.

```cpp
#include "tda.hpp"

tda::Averager avg({ .blockSize = 65536, .channels = 2, .inputBits = 24, .skipBlocks = 2 });

// interleaved frames; std::int64_t for integer input, double for float input (inputBits = 0)
while (/* more samples */)
  avg.add(std::span<std::int64_t const>(chunk));

std::vector<std::int64_t> out(65536 * 2);
avg.average(out, 24);                    // exact sum * 2^(24 - inputBits) / N, rounded once

std::vector<float> outF(65536 * 2);
avg.average(outF);                       // full scale ±1, rounded once to float

for (auto const &e : avg.noise())        // per channel, powers with full scale = 1
  /* e.inputNoise, e.residualNoise, e.signal */;
```

| Member | Meaning |
|---|---|
| `Config` | `blockSize` (frames, > 0), `channels` (> 0), `inputBits` (1…32 for integer input, 0 for float), `skipBlocks` |
| `add(span<int64_t const>)` | add integer samples in [−2^(bits−1), 2^(bits−1)), e.g. from `audio::decodeInt` |
| `add(span<double const>)` | add float samples, full scale ±1 |
| `blocks()`, `skipped()`, `pendingFrames()` | complete blocks averaged, blocks skipped, frames of the incomplete block (its position) |
| `average(span<int64_t>, outBits, first = 0)` | integer input only: average scaled to `outBits` (1…32), not clipped |
| `average(span<double>, first = 0)`, `average(span<float>, first = 0)` | average at full scale ±1 |
| `reset()` | start over with no blocks, not paused, keeping the configuration and the memory (constant time) |
| `pause(bool)` | pause or resume the averaging; takes effect at the next block boundary (at once on a boundary). While paused, added frames only advance the position |
| `paused()`, `pauseRequested()`, `pausedBlocks()` | the current block is discarded because of a pause; a pause is requested; blocks discarded while paused |
| `noise()` | `NoiseEstimate` for each channel, including the incomplete block's frames; empty with fewer than 2 complete blocks |
| `noiseReductionDb(n)` | 10·log10(n) |

`average()` writes the values from index `first` (frame × channels + channel)
on, as many as the span holds, so a part of the block can be computed:
`first + size` may be at most `blockSize * channels`. Misuse throws:
`std::invalid_argument` for a bad configuration (including a block whose
`blockSize * channels` doesn't fit in `size_t` on a 32-bit system) or wrong
sizes, `std::bad_alloc` when the memory isn't available, and
`std::logic_error` for averaging before a block is complete, or for the wrong
sample type.
