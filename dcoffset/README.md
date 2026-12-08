# dcoffset: ALSA plugin that adds an adjustable DC offset

The `dcoffset` ALSA plugin adds a DC offset to every sample on its way to the
sound card. You use it through the playback devices `dcoffset_to_default` and
`dcoffset_ess`. It is meant for measurement software such as REW
(Room EQ Wizard). A small terminal program, `dcoffset-ctl`, changes the offset
while audio is playing.

```
REW ──► pcm "dcoffset_to_default" ──► dcoffset plugin ──► plug:pulse ──► PipeWire ──► DAC
        (plug: any format → float)      (+ offset)
                                             ▲
                                             │ /dev/shm/alsa-dcoffset-default
                                       dcoffset-ctl
```

- **`libasound_module_pcm_dcoffset.so`**: an ALSA external filter plugin
  (`snd_pcm_extplug`). It works on float samples and reads the offset from
  shared memory on every transfer, so changes take effect immediately. Each
  change is ramped in over about 5 ms, which avoids a hard step. Playback only.
- **`dcoffset-ctl`**: sets the offset, either interactively or from the
  command line.

Offsets are in full-scale units: 1.0 is digital full scale, and the allowed
range is −1.0 … +1.0.

## Requirements

```bash
sudo apt install cmake g++ libasound2-dev
```

## Build and install

Install as a normal user into `~/.local`. No root is needed:

```bash
cd dcoffset
mkdir -p build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/.local
make
make install
```

This installs:

| File | Location |
|---|---|
| plugin | `~/.local/lib/alsa-lib/libasound_module_pcm_dcoffset.so` |
| control app | `~/.local/bin/dcoffset-ctl` |

The build also writes `build/asoundrc.dcoffset`, an ALSA config with the
plugin's install path already filled in.

`~/.local/bin` is on the `PATH` after the next login if the directory exists:
Debian/Raspberry Pi OS's `~/.profile` adds it. Until then, call the program as
`~/.local/bin/dcoffset-ctl`.

## Configure ALSA

Add the generated config to your user ALSA config. If you have no
`~/.asoundrc` yet, copy the file:

```bash
cp build/asoundrc.dcoffset ~/.asoundrc
```

If you already have an `~/.asoundrc`, append it instead:

```bash
cat build/asoundrc.dcoffset >> ~/.asoundrc
```

Check that the device is there:

```bash
aplay -L | grep -A1 '^dcoffset'
```

The output should be:

```
dcoffset_to_default
    Playback with adjustable DC offset (dcoffset-ctl)
dcoffset_ess
    DC offset, direct to ess DAC (bypasses PipeWire)
```

### What the config does

```
pcm_type.dcoffset {
    lib "/home/<user>/.local/lib/alsa-lib/libasound_module_pcm_dcoffset.so"
}

pcm.dcoffset_to_default {
    type plug
    slave.pcm {
        type dcoffset
        name "default"          # shared-memory block, dcoffset-ctl -n <name>
        slave.pcm "plug:pulse"  # through PipeWire/Pulse to its default output
    }
    hint { show on  description "Playback with adjustable DC offset (dcoffset-ctl)" }
}

pcm.dcoffset_ess {
    type plug
    slave.pcm {
        type dcoffset
        name "default"                     # same offset as "dcoffset_to_default"
        slave.pcm "plughw:CARD=ess,DEV=0"
    }
    hint { show on  description "DC offset, direct to ess DAC (bypasses PipeWire)" }
}
```

- **`pcm_type.dcoffset`** tells ALSA where the plugin is. You can leave it out
  if the `.so` is installed in ALSA's own plugin directory
  (`/usr/lib/aarch64-linux-gnu/alsa-lib`).
- **The outer `plug`** converts whatever format the application sends to
  float. The plugin itself accepts only float.
- **`slave.pcm`** is where the processed audio goes. In `dcoffset_to_default`,
  `plug:pulse` sends it on through PipeWire. In `dcoffset_ess`,
  `plughw:CARD=ess,DEV=0` sends it straight to the ess DAC; see
  [Direct to the DAC](#direct-to-the-dac-dcoffset_ess). For another card,
  change `CARD=ess` to a name from `aplay -l`.
- **`name`** selects the shared-memory block,
  `/dev/shm/alsa-dcoffset-<name>`. Several devices with different names can
  have independent offsets; address each one with `dcoffset-ctl -n <name>`.

## Use with REW

1. Start (or restart) REW after the ALSA config is in place.
2. In *Preferences → Soundcard*, select **`PCM:dcoffset_to_default`** as the
   **output** device (or **`PCM:dcoffset_ess`**, see
   [Direct to the DAC](#direct-to-the-dac-dcoffset_ess)). The input stays
   whatever you used before.
3. Run the control app in a terminal:

   ```bash
   dcoffset-ctl -V 2.97
   ```

The status line shows the current offset and whether a stream is playing:

```
+0.050000 FS (  +5.0000 %)   -26.02 dBFS   +148.500 mV  step 0.001  [playing]
```

The fields are the offset in full-scale units, in percent, its magnitude in
dBFS, and, with `-V`, in mV.

## Direct to the DAC (dcoffset_ess)

`dcoffset_ess` sends the audio straight to the ess DAC, without PipeWire. Then
PipeWire's volume and processing can't change the offset, so it reaches the
DAC exactly as set. Both devices use the same offset (`name "default"`), so
`dcoffset-ctl` controls either one without `-n`.

PipeWire normally keeps the card open. Opening `dcoffset_ess` then fails with
"Device or resource busy". So:

1. Make PipeWire release the card:

   ```bash
   pactl set-card-profile alsa_card.platform-ess-sound off
   ```

2. In REW, select **`PCM:dcoffset_ess`** as the output and measure as usual.

3. Give the card back to PipeWire when you're done:

   ```bash
   pactl set-card-profile alsa_card.platform-ess-sound output:stereo-fallback
   ```

While the card is released, no other program can play through it via
PipeWire, and a stream on `dcoffset_to_default` (which goes through PipeWire) has no
output. `pactl list cards` shows the card names and their profiles.

## dcoffset-ctl reference

```
dcoffset-ctl [options] [offset]
  offset        set this offset (full-scale units, -1..1) and exit
  -n <name>     shared-memory block, matches 'name' in the plugin config (default: default)
  -s <step>     step for '+' / '-'            (default: 0.001)
  -V <volts>    DAC output at full scale (peak), to also show volts
  -g            print the current offset and exit
  --help        show this help
```

Keys in interactive mode:

| Key | Action |
|---|---|
| `+` / `-` | offset + / − step |
| `*` / `/` | step × 10 / step ÷ 10 |
| `0`–`9`, `.` | start typing a value. While typing, `-` / `+` set its sign, **Enter** applies, **Esc** cancels, **Backspace** edits |
| `z` | offset 0 |
| `q`, Ctrl-C | quit. The offset stays in effect. |

Non-interactive examples:

```bash
dcoffset-ctl 0.05        # set +5 % FS
dcoffset-ctl -- -0.1     # negative values need "--" so they aren't read as options
dcoffset-ctl -g          # print the current offset
```

`-V` takes the DAC's full-scale **peak** output voltage. For the PCM5102A
(2.1 V RMS) that is about 2.97 V. Measure your own setup for exact mV values.

The offset is kept in `/dev/shm` until reboot. After a reboot it starts at 0.

## Things to know

- **DC has to survive the whole signal path.** The DAC output has to be
  DC-coupled; the PCM5102A's is. Anything after the DAC that is AC-coupled
  removes the offset.
- **PipeWire scales DC like any other signal.** With `dcoffset_to_default`, keep the sink
  volume at 100 % (`wpctl status` shows `vol: 1.00`), or the offset is scaled
  too. Filters in the chain, such as a high-pass, would remove it.
  `dcoffset_ess` avoids both.
- **Offset plus signal can exceed full scale.** Anything beyond ±1.0 is clipped
  further down the chain.
- **One offset applies to all channels.**
- **Each change ramps over about 5 ms**, and every new stream starts from 0 and
  ramps up to the set offset.

## Optional: make dcoffset_to_default the default playback device

Use this only for applications that can't select a device by name. REW
doesn't need it. Every program that plays through ALSA's `default` device then
goes through the plugin.

A plain `pcm.!default` in `~/.asoundrc` **does not work** while PipeWire/Pulse
is running. Its config (`/etc/alsa/conf.d/99-pulse.conf`) sets the default from
a hook that runs after `~/.asoundrc` is read, so it would override yours. Load
your default through a hook as well:

1. Create `~/.asoundrc.dcoffset-default`:

   ```
   pcm.!default {
       type asym
       playback.pcm "dcoffset_to_default"
       capture.pcm "pulse"
   }
   ```

2. Append this to `~/.asoundrc`:

   ```
   @hooks [
       {
           func load
           files [ "~/.asoundrc.dcoffset-default" ]
           errors false
       }
   ]
   ```

To undo it, remove the `@hooks` block.

## Uninstall

```bash
rm ~/.local/lib/alsa-lib/libasound_module_pcm_dcoffset.so ~/.local/bin/dcoffset-ctl
```

```bash
rm -f /dev/shm/alsa-dcoffset-*
```

Then remove the `pcm_type.dcoffset`, `pcm.dcoffset_to_default` and `pcm.dcoffset_ess`
entries from `~/.asoundrc`, or delete the file if it contains nothing else.
