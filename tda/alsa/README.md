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
     settings:  block 65536 frames (1.365 s), skip 2 block(s), started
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
- **settings**: the block size and skip for the next `start` or `reset`,
  whether averaging is started, and whether bypass or hold is on. **in use**
  appears when the skip differs from the one the running averaging uses: a
  new skip takes effect with `start` or `reset`. A new block size restarts a
  started averaging at once.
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

Whenever REW restarts its capture stream, for example when you stop and start
the RTA or a measurement, the averaging also restarts from block 1.

## tda-ctrl reference

```
tda-ctrl [-n <name>] <command> [<command> ...]
```

| Command | Meaning |
|---|---|
| `set-blocksize <frames>` | block size for the next start: the period of the signal in frames. Multipliers: `ki`/`Ki`, `Mi`, `Gi` (2^10, 2^20, 2^30) and `k`/`K`, `M`, `G` (10^3, 10^6, 10^9), e.g. `64ki` = 65536, `48k` = 48000; a fraction is allowed if the result is whole (`1.5Mi`). With the suffix `ms` or `s`, a time, converted at the rate of the last stream (e.g. `set-blocksize 100ms`). If averaging is started and the size differs from the current one, the averaging restarts from block 1 with the new size, as with `reset` |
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
