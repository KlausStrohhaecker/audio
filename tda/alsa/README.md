# tda ALSA plugin: time-domain averaging on a live stream

The `tda` ALSA plugin averages a periodic signal while it is being played or
recorded. Once you start averaging with the control app `tda-ctrl`, the
plugin no longer passes the incoming samples through. Instead it outputs the
running average of all complete blocks so far, and updates that average with
every new block. Noise that differs from block to block keeps dropping,
by 10·log10(N) dB after N blocks. The repeating signal stays.

```
recording app ◄── pcm "tda_capture" ◄── tda plugin ◄── plug:pulse ◄── PipeWire ◄── ADC
                  (plug: format)          (average)
                                             ▲  │
                                             │  ▼ /dev/shm/alsa-tda-default
                                           tda-ctrl
```

- **`libasound_module_pcm_tda.so`**: an ALSA external filter plugin
  (`snd_pcm_extplug`). It works on capture and playback streams. It uses the
  same averaging code as the `tda` command-line tool (`tda_core`, see
  [../README.md](../README.md)).
- **`tda-ctrl`**: sets the block size; starts, stops, resets, bypasses and
  holds the averaging; and shows its progress and noise estimate.

## How it works

The block size must be the period of the signal in frames, or a whole
multiple of it, exactly to the sample.

| State | Output |
|---|---|
| stopped (`stop`, or never started) | the input, unchanged |
| started, skipping the first `set-skip` blocks | the input, unchanged |
| collecting the first block | the input, unchanged |
| averaging | for each position in the block, the average of all complete blocks at that position |
| averaging, bypass on | the input, unchanged; the averaging continues in the background |
| averaging, hold on | the average reached so far, frozen; new blocks are not averaged |

Bypass and hold are independent. Bypass decides what is output; hold decides
whether the average is still updated. With both on, the input passes through
and the average stays frozen.


- **Blocks start where the averaging starts.** The first frame after
  `start` is position 0 of block 1. Where that falls within the signal's
  period doesn't matter, because the signal is periodic.
- **The output for a block is the average of the blocks before it.** Each
  incoming frame is output as the average at its position first, and only then
  added to the sums. Averaging adds no delay.
- **Any block size works with any ALSA setup.** The plugin splits each transfer
  at block boundaries, so the block size doesn't have to fit the period or
  buffer size: it can be smaller than a period or larger than the whole
  buffer.
- **The work per frame is constant.** Every frame is added to the sums and the
  noise statistics as it arrives, so completing a block causes no extra work,
  even for blocks of millions of frames. The status, including the noise
  estimate, is updated with every transfer.
- **Integer formats are averaged exactly.** The sums are 128-bit integers,
  and each output sample is rounded once (to the nearest value, ties to
  even). Float streams use compensated summation.
- **The averaging restarts from block 1** on `start`, and also every time
  the stream is (re)started, including after an xrun (overrun/underrun): a
  dropout breaks the block alignment. A restart with unchanged settings
  reuses the memory.
- **Bypass takes effect at once.** It switches the output between the
  average and the input with the next transfer. Turning it off returns to the
  average, which now also includes the blocks that came in while it was on.
- **Hold and its release take effect at the next block boundary.** A block
  that is underway when you hold is still completed and averaged. A block
  underway when you release the hold is discarded, and averaging resumes with
  the next full block. That keeps every position at the same number of blocks.
  The output during a hold is the frozen average, at every position of the
  block, again and again.
- **Supported sample formats:** S16, S24 (in 32 bits), S24_3LE, S32 and FLOAT,
  with the same format on both sides of the plugin. The `plug` in front of it
  in the provided devices converts everything else.

## Requirements

```bash
sudo apt install cmake g++ libasound2-dev
```

The code needs C++23 (GCC 13 or newer). Debian 13 / Raspberry Pi OS based on it, and
Ubuntu 24.04, have that.

## Build and install

Install as a normal user into `~/.local`. No root is needed:

```bash
cd tda
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=$HOME/.local
cmake --build build
cmake --install build
```

This installs:

| File | Location |
|---|---|
| plugin | `~/.local/lib/alsa-lib/libasound_module_pcm_tda.so` |
| control app | `~/.local/bin/tda-ctrl` |
| command-line tool | `~/.local/bin/tda` |

The build also writes `build/asoundrc.tda`, an ALSA config with the plugin's
install path already filled in. To build only the command-line tool, without
ALSA, pass `-DTDA_ALSA=OFF`.

`~/.local/bin` is on the `PATH` after the next login if the directory exists:
Debian's `~/.profile` adds it. Until then, call the program as
`~/.local/bin/tda-ctrl`.

## Configure ALSA

Add the generated config to your user ALSA config. If you have no
`~/.asoundrc` yet, copy the file:

```bash
cp build/asoundrc.tda ~/.asoundrc
```

If you already have an `~/.asoundrc`, append it instead:

```bash
cat build/asoundrc.tda >> ~/.asoundrc
```

Check that the devices are there:

```bash
arecord -L | grep -A1 '^tda'
```

The output should be:

```
tda_capture
    Capture with time-domain averaging (tda-ctrl)
tda_playback
    Playback with time-domain averaging (tda-ctrl -n playback)
```

### What the config does

```
pcm_type.tda {
    lib "/home/<user>/.local/lib/alsa-lib/libasound_module_pcm_tda.so"
}

pcm.tda_capture {
    type plug
    slave.pcm {
        type tda
        name "default"          # shared-memory block: tda-ctrl (without -n)
        slave.pcm "plug:pulse"
    }
    hint { show on  description "Capture with time-domain averaging (tda-ctrl)" }
}

pcm.tda_playback {
    type plug
    slave.pcm {
        type tda
        name "playback"
        slave.pcm "plug:pulse"
    }
    hint { show on  description "Playback with time-domain averaging (tda-ctrl -n playback)" }
}
```

- **`pcm_type.tda`** tells ALSA where the plugin is. You can leave it out if
  the `.so` is installed in ALSA's own plugin directory.
- **The outer `plug`** converts the application's format to one the plugin
  takes. Formats the plugin supports pass through unchanged, so a 24-bit
  recording stays 24-bit and is averaged exactly.
- **`slave.pcm`** is where the audio comes from (capture) or goes to
  (playback). `plug:pulse` goes through PipeWire/Pulse. Keep a `plug` in
  front of the slave: a bare `pulse` slave fails with "Slave PCM not usable".
- **`name`** selects the shared-memory block `/dev/shm/alsa-tda-<name>`,
  which holds the settings and status. `tda-ctrl -n <name>` addresses it. Give
  every device its own name: two streams that are open at the same time on
  one name both follow `start`, and their status overwrites each other's.

The file also has a commented-out `tda_capture_hw` device that records
straight from a sound card (`plughw:CARD=…`), bypassing PipeWire. With that,
no PipeWire resampling or volume sits between the converter and the
averaging. PipeWire has to release the card first:
`pactl set-card-profile <card> off` (`pactl list cards` shows the names).

## Use

1. Play a periodic test signal in a loop, and know its length in frames. For
   example, use an MLS or a periodic noise of 65536 samples, played at the same
   sample rate as the recording.
2. Open **`tda_capture`** as the recording device in your application. The
   recording passes through unchanged for now.
3. Start averaging:

   ```bash
   tda-ctrl set-blocksize 64ki set-skip 2 start
   ```

   Commands run in order. `set-skip 2` discards the first two blocks, for
   example while the loop settles.
4. Follow the progress:

   ```bash
   tda-ctrl status -f
   ```

   ```
   tda 'default': averaging
     stream:    capture, S24_3LE, 2 ch, 48000 Hz
     settings:  block 65536 frames (1365 ms, 0.732421875 Hz), skip 2 block(s), started
     progress:  37 block(s) averaged, 2 skipped, 0 held, position 12345 / 65536
     output:    the average
     updating:  yes
     averages: 37 -> noise reduction for uncorrelated noise: 15.68 dB (amplitude factor 1/6.08)
     estimate, levels RMS dBFS:  input noise  ->  residual noise    signal    SNR in -> out
       ch  1:                     -71.20   ->     -86.88        -12.04    59.16 dB -> 74.84 dB
       ch  2:                     -71.35   ->     -87.03        -12.06    59.29 dB -> 74.97 dB
   ```

5. From the first averaged block on, the application records the average.
6. Optionally, while averaging:

   ```bash
   tda-ctrl bypass          # listen to / record the raw input; averaging continues
   tda-ctrl bypass off      # back to the average
   tda-ctrl hold            # freeze the average (from the next block boundary)
   tda-ctrl hold off        # continue averaging (from the next block boundary)
   tda-ctrl reset           # start over from block 1
   ```

7. Stop with:

   ```bash
   tda-ctrl stop
   ```

   The recording is passed through unchanged again.

To average a playback stream instead, open `tda_playback` and add `-n playback`
to every `tda-ctrl` command.

### Reading the status

- **First line**: the state: idle, skipping initial blocks, collecting the
  first block, averaging, or error. It shows "no stream running" when no
  frames have passed for 300 ms.
- **stream**: direction, sample format, channels and rate of the current (or
  last) stream.
- **settings**: the block size and skip for the next `start` or `reset`
  (the block size also as a duration and as the frequency at which the block
  repeats: the spacing of the lines in a spectrum of the averaged output.
  The frequency is printed with full precision, to paste into a signal
  generator such as REW's: a test tone at that frequency, or a whole
  multiple of it, repeats exactly every block),
  whether averaging is started, and whether bypass or hold is on. **in use**
  appears when the skip differs from the one the running averaging uses: a
  new skip takes effect with `start` or `reset`. A new block size restarts a
  started averaging at once.
- **tone**: only when the block size was given as a frequency
  (`set-blocksize 1000.20Hz`): the tone to set in the generator, with the
  frequency it was picked for if that differs and the `dev` band searched, and how many of its cycles the
  block holds. A **hint** line may follow it, naming a nearby tone with a
  shorter block. If the stream now runs at another sample rate than the one
  the block was computed for, it says so: set the block size again.
- **progress**: blocks averaged, skipped and not averaged because of hold
  ("held"), and the position in the current block.
- **output**: the average, or the input (bypass, or no complete block yet).
- **updating**: whether new blocks are averaged. With hold, it shows whether the
  hold is pending (until the block boundary), in effect, or being released.
- **averages**: the theoretical noise reduction, 10·log10(N) dB for N blocks.
- **estimate**, for each channel (up to 8): the input noise from how much each
  sample position varies from block to block, the residual noise left in the
  average (input noise / N), and the signal power. The SNR before and after
  averaging follows from these. The estimate needs two blocks.
- **no repeating signal found**: the averaged block contains no signal. Usually
  the block size doesn't match the period, so the signal averages out like
  noise. **the input is digital silence**: all samples are zero.

## Example: RME ADI-2 Pro direct, for REW

This setup defines `rme-tda`, one device for both directions on an RME
ADI-2 Pro, without PipeWire in between:

- **Capture** goes through the tda plugin. Its shared-memory name is `rme`, so
  every command is `tda-ctrl -n rme …`.
- **Playback** goes straight to the card, unchanged.

Because REW plays and records on the same card, both use one sample clock, as
averaging requires.

The ADI-2 Pro takes only S32_LE, 2 channels. Its ALSA card id contains the
serial number: `Pro57924248` here. Check yours with `cat /proc/asound/cards`.

`~/.asoundrc`:

```
pcm_type.tda {
    lib "/home/<user>/.local/lib/alsa-lib/libasound_module_pcm_tda.so"
}

pcm.rme-tda {
    type asym
    playback.pcm "plughw:CARD=Pro57924248,DEV=0"
    capture.pcm {
        type plug
        slave.pcm {
            type tda
            name "rme"                              # tda-ctrl -n rme
            slave.pcm "hw:CARD=Pro57924248,DEV=0"   # S32_LE, passed through unconverted
        }
    }
    hint {
        show on
        description "RME ADI-2 Pro direct, capture with time-domain averaging (tda-ctrl -n rme)"
    }
}
```

- **The capture slave is `hw:`, not `plughw:`.** The card's S32 samples reach
  the plugin unconverted and are averaged exactly. The outer `plug` converts
  them to whatever format REW asks for, for example float.
- **The sample rate** is whatever REW selects; the card supports 44.1 kHz to
  768 kHz.

Check that the device is there:

```bash
arecord -L | grep -A1 '^rme-tda'
```

### PipeWire and the card

`rme-tda` opens the card directly, so PipeWire must not be using it at that
moment. If no sound is playing through the ADI-2 Pro, PipeWire suspends the
card after a few seconds and `rme-tda` opens fine. If REW reports the device
as busy, make PipeWire release the card:

```bash
pactl set-card-profile alsa_card.usb-RME_ADI-2_Pro__57924248__328AB5BA45481C8-00 off
```

Give it back when you're done:

```bash
pactl set-card-profile alsa_card.usb-RME_ADI-2_Pro__57924248__328AB5BA45481C8-00 output:analog-stereo+input:analog-stereo
```

`pactl list cards short` shows the card names.

### Measuring with REW

1. Start (or restart) REW after the ALSA config is in place.
2. In *Preferences → Soundcard*, select `rme-tda` as both the **output** and the
   **input** device. REW lists it as `PCM:rme-tda`. Set the sample rate, for
   example 48 kHz.
3. Play a periodic test signal in a loop, and know its length in samples.
   For example, use REW's generator with a periodic noise whose length you
   set, such as 65536 samples.
4. Start averaging with that length as the block size:

   ```bash
   tda-ctrl -n rme set-blocksize 64ki set-skip 2 start
   ```

5. Watch the noise drop:

   ```bash
   tda-ctrl -n rme status -f
   ```

   From the first averaged block on, REW sees the running average of the
   recording.
6. Freeze the result once it is good enough, or listen to the raw input
   without losing the average:

   ```bash
   tda-ctrl -n rme hold
   ```

   ```bash
   tda-ctrl -n rme bypass
   ```

   `hold off` and `bypass off` undo them; `reset` starts over from block 1.
7. Stop averaging; the input passes through unchanged again:

   ```bash
   tda-ctrl -n rme stop
   ```

For REW's spectrum (RTA), pick the block size as described in
[The averaged output in a spectrum](#the-averaged-output-in-a-spectrum):
a whole number of signal periods, and at least the FFT length;
`set-blocksize <period> fft <FFT size>` picks it.

Whenever REW restarts its capture stream, for example when you stop and start
the RTA or a measurement, the averaging also restarts from block 1.

## tda-ctrl reference

```
tda-ctrl [-n <name>] <command> [<command> ...]
```

| Command | Meaning |
|---|---|
| `set-blocksize <frames> [fft <size>]`, `set-blocksize <f>Hz [dev <band>] [fft <size>]` | block size for the next start: the period of the signal in frames. Multipliers: `ki`/`Ki`, `Mi`, `Gi` (2^10, 2^20, 2^30) and `k`/`K`, `M`, `G` (10^3, 10^6, 10^9), e.g. `64ki` = 65536, `48k` = 48000; a fraction is allowed if the result is whole (`1.5Mi`). With the suffix `ms` or `s`, a time, converted at the rate of the last stream (e.g. `set-blocksize 100ms`). With the suffix `Hz`, a test-tone frequency: within ±1 % (or `dev <band>`: a percentage, or a frequency such as `0.5Hz`; `dev 0` = exactly as given), the frequency with as many decimals whose block is shortest (with `fft`: closest to the FFT size) is picked and printed, to be set in the generator; see [Tone frequencies](#tone-frequencies-with-few-decimals). With `fft <size>`, `<frames>` is the signal period, and the block becomes the smallest whole number of periods covering an FFT of `<size>`, e.g. `set-blocksize 96 fft 32ki` = 32832 (342 periods). If averaging is started and the size differs from the current one, the averaging restarts from block 1 with the new size, as with `reset` |
| `set-skip <blocks>` | initial blocks to discard at the next start (default 0) |
| `start` | start averaging with the current settings. If it is already running, it starts over from block 1 |
| `stop` | stop averaging; the input passes through again |
| `reset` | stop, then start: the averaging starts over from block 1, with the current settings |
| `bypass [on\|off]` | `on` (the default): output the input while the averaging continues in the background. `off`: output the average again. Takes effect at once |
| `hold [on\|off]` | `on` (the default): pause the averaging at the next block boundary; the output stays the average reached so far. `off`: resume at the next block boundary |
| `status` | show settings, progress and noise estimate. This is the default command |
| `status -f` | keep updating the status until Ctrl-C |

| Option | Meaning |
|---|---|
| `-n <name>` | shared-memory block, matches `name` in the plugin config (default: `default`) |
| `-h`, `--help` | show the help |

`start`, `stop` and `reset` end a hold, and so does a block-size change that
restarts the averaging. Bypass stays as set until you change
it, also across `start` and `stop`.

Example: hold the average, then later continue:

```bash
tda-ctrl -n rme hold
tda-ctrl -n rme hold off
```

The settings, whether averaging is started, and bypass and hold are kept in
`/dev/shm` until reboot. A stream opened while averaging is started averages from its first
frame. After a reboot, everything starts at zero: no block size, stopped.

## The averaged output in a spectrum

The output of the plugin is the averaged block, played over and over, so it
repeats exactly every block. A signal that repeats every *B* samples only has
energy at multiples of *fs* / *B*. In a spectrum analyzer (REW's RTA, for
example) the averaged output therefore shows **lines spaced fs / B apart**,
with an extremely low floor in between, instead of a smooth noise floor.

The noise left after averaging causes most of these lines. It is frozen into
the averaged block and repeats with it. Its total power is what the status
shows as "residual noise", but instead of spreading over every FFT bin it
piles up on the *B* / 2 frequencies a *B*-sample block can contain.

Example: a 1 kHz sine at 96 kHz (one period = 96 samples) with a block of 192
samples. The lines are 96000 / 192 = 500 Hz apart, at 500 Hz, 1.5 kHz, 2 kHz,
2.5 kHz and so on, up to 48 kHz:

- **Lines that are not multiples of the signal frequency** (500 Hz, 1.5 kHz,
  2.5 kHz, …) cannot come from the signal. They are purely residual noise,
  which makes them a handy reference level.
- **Lines at multiples of the signal frequency** (2 kHz, 3 kHz, …) are where
  harmonic distortion appears. There, residual noise and distortion add up and
  can't be told apart. A harmonic is only visible where it rises above the
  residual-noise lines next to it.
- **The level of each line** is roughly the residual noise power divided by
  *B* / 2. For example, −162 dBFS residual over 96 lines is about −182 dBFS
  per line, about −139 dBc relative to a −43 dBFS RMS sine.

The block size hardly changes how low the lines get after a given time. A
larger block collects fewer averages in the same time, so more residual noise
is left, but spreads it over proportionally more lines. Small blocks give no
better result, only a spikier-looking spectrum.

**For spectrum measurements**, choose a block that is

- a whole number of signal periods, exactly. Otherwise the signal itself
  averages away, see [Things to know](#things-to-know); and
- at least as long as the analyzer's FFT. The lines are then at most one FFT
  bin apart, and the residual noise looks like an ordinary noise floor, with
  harmonics standing out as separate peaks.

`set-blocksize` picks such a block for you when you give the period and
the FFT size:

```bash
tda-ctrl -n rme set-blocksize 96 fft 32ki
```

That gives 32832 frames, 342 periods of 1 kHz at 96 kHz. Choosing by hand,
for the 1 kHz / 96 kHz example with REW's 32k FFT, `set-blocksize 96ki` works too:
98304 samples = 1024 periods. `32ki` does **not**: 32768 / 96 = 341.33
periods, so the sine would cancel. The nearest whole numbers of periods are
32736 (341) and 32832 (342) samples.

### Why the noise floor looks rough

With the averaged output, the noise floor in an analyzer such as REW looks
much rougher than without averaging, even with many analyzer averages: the
bins scatter by ±10 dB and more, with deep dips. That is expected.

Normally each FFT the analyzer takes sees new noise, and averaging, say, 32
of them pulls every bin towards its mean: a smooth floor. The averaged
output instead repeats one block, and the residual noise in it is frozen:
the analyzer looks at the same noise again and again. With a 64ki block and
a 32ki FFT at 75 % overlap, the FFTs start at only 8 different points of the
block, all overlapping the same frozen noise. The analyzer's averages are
then only a few looks at one noise pattern, and a single noise spectrum
scatters by about ±5–6 dB per bin (it follows an exponential distribution).

A simulation of that case (rectangular window, 75 % overlap, 32 averages, a
64ki block averaged 1000 times):

| | Spread per bin (std) | 1 %..99 % range |
|---|---|---|
| Input noise, 32 averages | 1.3 dB | 6 dB |
| Averaged output, 32 averages | 2.6 dB | 12 dB |
| Averaged output, single FFT | 5.6 dB | 27 dB |

The mean level is 30.0 dB lower, 10 · log10(1000), as expected.

Reading and smoothing it:

- **Read the middle of the band**, not its peaks or dips. Its mean is the
  residual noise floor; the **residual noise** in `tda-ctrl status` gives
  the same as one number. Harmonics are lines that stand clear of the band.
- **Smooth in the analyzer**, e.g. 1/24 or 1/48 octave in REW. Smoothing
  averages neighbouring bins, which works on frozen noise. More analyzer
  averages do not help.
- **A block equal to the FFT length** (`32ki` for a 32ki FFT) makes every FFT
  see exactly one block: each FFT line is one bin, without the leakage a
  rectangular window gives when half the lines of a 64ki block fall between
  the bins of a 32ki FFT. The floor stays as rough.
- **A longer block** shows the analyzer more independent noise, so its
  averages smooth more. But in the same measuring time it gets fewer
  averages, and the floor is higher by the same factor. See below.

#### Finding low-level harmonics: block length or measuring time?

A harmonic stands out once it is above the highest noise peaks near it, not
just above the mean floor. Two things set those peaks: the mean floor per
FFT bin, which for the same number of averages does not depend on the block
length, and how far the peaks stick out above it, which a longer block
reduces. Simulated with the analyzer settings above; "noise peaks" is the
level that only 0.1 % of the bins exceed, the level a harmonic must beat:

| Block | Measuring time | Averages | Noise peaks |
|---|---|---|---|
| = FFT length | T | 1000 | 0 dB (reference) |
| 8 × FFT length | T | 125 | +4.3 dB |
| 8 × FFT length | 8 T | 1000 | −4.8 dB |
| = FFT length | 8 T | 8000 | −8.9 dB |

- With the same number of averages, a longer block helps (−4.8 dB), but it
  takes 8 times as long.
- The same 8 times the measuring time spent on more averages of a block
  equal to the FFT length helps more (−8.9 dB).
- In the same measuring time, a longer block is worse (+4.3 dB).

So for harmonics: a block equal to the FFT length, and a longer measurement.
Read the spectrum unsmoothed. A harmonic is a single line clearly above the
band of noise around it. Smoothing averages it with its neighbouring bins and
lowers it, by around 10 dB at 1/48 octave and a few kHz. Use smoothing to
read the floor, not the harmonics.

### Tone frequencies with few decimals

A tone repeats exactly in a block only if the block holds a whole number of
its cycles: *f* · *B* / *fs* must be a whole number. Signal generators often
take only a few decimals; REW's, for example, takes two. The fewer factors
the frequency shares with the sample rate, the longer the block:

| Tone at 96 kHz | Shortest block |
|---|---|
| 1000 Hz | 96 frames (1 cycle) |
| 1000.20 Hz | 160000 frames (1667 cycles) |
| 1000.37 Hz | 9600000 frames = 100 s (100037 cycles) |

Give the frequency with the suffix `Hz`, with as many decimals as the
generator takes. `tda-ctrl` then looks at every frequency with that many
decimals within ±1 % (or the band given with `dev`) and picks the one whose
block is shortest; with `fft`, whose block of whole periods is closest to
the FFT size. Ties go to the frequency nearest the one you gave. It prints
the frequency to set in the generator:

```bash
tda-ctrl -n rme set-blocksize 1000.20Hz fft 32ki
```

```
1000.20 Hz would need a block of 160000 frames; in 990.20 .. 1010.20 Hz, 1000.00 Hz (-0.02 %) gives the shortest block
>>> set the generator to 1000.00 Hz
1000.00 Hz at 96000 Hz repeats exactly every 96 frames (1 cycle(s))
342 period(s) of 96 frames (1 ms, 1000 Hz) cover the FFT of 32768
block size 32832 frames (342 ms, 2.9239766081871346 Hz)
```

The band:

| `dev` | Band |
|---|---|
| (none) | ±1 % |
| `dev 0.5` or `dev 0.5%` | ±0.5 % |
| `dev 0.5Hz` | ±0.5 Hz |
| `dev 0` | exactly the frequency given |

If the frequency is kept as given (with `dev 0`, or a band too narrow to
find a better one), `set-blocksize` still names the best tone within ±1 %
as a hint, with the command for it:

```
1000.20 Hz, as given (dev 0)
1000.20 Hz at 96000 Hz repeats exactly every 160000 frames (1667 cycle(s))
1 period(s) of 160000 frames (1667 ms, 0.6 Hz) cover the FFT of 32768
hint: 1000.00 Hz (-0.02 %, best with dev 1 %) would need a block of only 32832 frames: set-blocksize 1000.00Hz fft 32768
block size 160000 frames (1667 ms, 0.6 Hz)
```

More decimals give more choice: `1234.56Hz fft 64ki` picks 1239.04 Hz
(121 cycles in 9375 frames, 7 of them = 65625 frames), and
`1000.00001Hz fft 32ki` finds 996.09375 Hz, whose block is exactly 32768.
A band with more than 5 million candidate frequencies is refused: narrow it
or use fewer decimals.

`tda-ctrl status` then shows the tone to set in the generator, with the
decimals you gave, in its own line; also the frequency it was picked for, if
that differs:

```
  tone:      1000.00 Hz (picked for 1000.20 Hz with dev 1 %, -0.02 %): 342 cycle(s) per block (342 x 1 cycle(s) in 96 frames)
```

If the frequency you gave was already the best in the band, it says so,
with the band: `tone:      1000.20 Hz (best with dev 0.1 Hz): 1667 cycle(s) per block`.
With `dev 0`, no band is shown. When the frequency was kept as given and a tone
within ±1 % would need a shorter block, a `hint:` line follows, as in the
`set-blocksize` output:

```
  tone:      1000.20 Hz: 1667 cycle(s) per block
  hint:      1000.00 Hz (-0.02 %, best with dev 1 %) would need a block of only 32832 frames: set-blocksize 1000.00Hz fft 32768
```

A block of more than 64 MB of memory gets a note (100 s at 96 kHz is about
600 MB for 2 channels). If the generator can produce FFT-bin frequencies
(*fs* · *k* / *N*) exactly, `set-blocksize <N>` with the FFT length *N* fits
them all.

The rate is that of the last stream: run the stream once before giving a
frequency, and set it again after changing the sample rate.

## Things to know

- **The block size has to match the period exactly.** A period of 65536
  samples needs `set-blocksize 65536`; 65535 or 65537 smears the signal over
  the block, and it cancels out the longer you average. The "no repeating
  signal found" hint usually means this.
- **Playback and recording must share one sample clock.** If the test signal
  comes from a different device than the one recording it, the two clocks
  drift apart and the period in recorded samples isn't a whole number. The
  signal then smears, just as with a wrong block size. Use the same interface
  for playback and capture. Also make sure nothing resamples in between.
- **Dropouts restart the averaging.** Every xrun and every stream restart
  starts again from block 1, as `start` does. A growing block count in
  `status -f` shows that the stream is running smoothly.
- **Memory:** 32 bytes per sample in a block, i.e. 32 × block size × channels.
  65536 frames in stereo take 4 MB, and 1048576 frames take 64 MB. If the
  memory can't be allocated, the status shows an error and the stream passes
  through. On a 32-bit system, a block size × channels of 2^32 or more is
  refused with "block size too large for this system".
- **Starting and restarting are cheap too.** `start` only reserves the
  memory; it is filled as the first block comes in. A restart, for example after
  an xrun, doesn't clear anything: the first block of the new run overwrites
  the old values. No step needs time proportional to the block size.
- **One averaging per name.** Use different `name`s for devices that are open
  at the same time.
- **Only the first 8 channels** get a noise estimate in the status. All
  channels are averaged.

## Uninstall

```bash
rm ~/.local/lib/alsa-lib/libasound_module_pcm_tda.so ~/.local/bin/tda-ctrl ~/.local/bin/tda
```

```bash
rm -f /dev/shm/alsa-tda-*
```

Then remove the `pcm_type.tda`, `pcm.tda_capture` and `pcm.tda_playback`
entries from `~/.asoundrc`, or delete the file if it contains nothing else.
