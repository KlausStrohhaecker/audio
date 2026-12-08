/* pcm_dcoffset.c: ALSA external filter plugin ("type dcoffset") that adds an
 * adjustable DC offset to every sample of a playback stream.
 *
 * The plugin works on FLOAT samples on both sides; put a "plug" in front of
 * it (and behind it if the slave can't take float) for format conversion.
 * The offset is read from shared memory (/dev/shm/alsa-dcoffset-<name>) at
 * every transfer, so dcoffset-ctl can change it while the stream runs.
 * Changes are ramped linearly over ~5 ms to avoid steps.
 *
 * Config:
 *   pcm.x {
 *     type dcoffset
 *     slave.pcm "plug:pulse"   # where the processed audio goes
 *     name "default"           # optional, selects the shared-memory block
 *   }
 */

#include <alsa/asoundlib.h>
#include <alsa/pcm_external.h>

#include "dcoffset_shm.h"

typedef struct
{
  snd_pcm_extplug_t ext;
  dcoffset_shm_t   *shm;
  float             cur;         /* offset applied to the last frame */
  float             target;      /* offset the ramp is heading to */
  float             inc;         /* per-frame ramp increment */
  snd_pcm_uframes_t ramp_left;   /* frames left in the current ramp */
  snd_pcm_uframes_t ramp_frames; /* ramp length */
} dcoffset_t;

static inline float *area_ptr(const snd_pcm_channel_area_t *a, snd_pcm_uframes_t offset)
{
  return (float *) ((char *) a->addr + (a->first + a->step * offset) / 8);
}

static snd_pcm_sframes_t dc_transfer(snd_pcm_extplug_t            *ext,
                                     const snd_pcm_channel_area_t *dst_areas, snd_pcm_uframes_t dst_offset,
                                     const snd_pcm_channel_area_t *src_areas, snd_pcm_uframes_t src_offset,
                                     snd_pcm_uframes_t size)
{
  dcoffset_t *d      = ext->private_data;
  float       target = dcoffset_shm_get(d->shm);

  if (target != d->target)
  {
    d->target    = target;
    d->ramp_left = d->ramp_frames;
    d->inc       = (target - d->cur) / (float) d->ramp_frames;
  }

  snd_pcm_uframes_t done = 0;
  while (done < size)
  {
    /* ramp section (offset changes per frame), then constant section */
    snd_pcm_uframes_t n    = size - done;
    int               ramp = d->ramp_left > 0;
    if (ramp && n > d->ramp_left)
      n = d->ramp_left;

    for (unsigned int ch = 0; ch < ext->channels; ch++)
    {
      const float *src  = area_ptr(&src_areas[ch], src_offset + done);
      float       *dst  = area_ptr(&dst_areas[ch], dst_offset + done);
      unsigned int sinc = src_areas[ch].step / 32;
      unsigned int dinc = dst_areas[ch].step / 32;

      if (ramp)
        for (snd_pcm_uframes_t i = 0; i < n; i++)
          dst[i * dinc] = src[i * sinc] + d->cur + d->inc * (float) (i + 1);
      else
        for (snd_pcm_uframes_t i = 0; i < n; i++)
          dst[i * dinc] = src[i * sinc] + d->cur;
    }

    if (ramp)
    {
      d->ramp_left -= n;
      d->cur = d->ramp_left ? d->cur + d->inc * (float) n : d->target;
    }
    done += n;
  }

  __atomic_fetch_add(&d->shm->frames, (uint32_t) size, __ATOMIC_RELAXED);
  return size;
}

static int dc_init(snd_pcm_extplug_t *ext)
{
  dcoffset_t *d = ext->private_data;
  /* ramp up from 0 at stream start */
  d->cur         = 0.0f;
  d->target      = 0.0f;
  d->ramp_left   = 0;
  d->ramp_frames = ext->rate / 200 + 1; /* ~5 ms */
  return 0;
}

static int dc_close(snd_pcm_extplug_t *ext)
{
  dcoffset_t *d = ext->private_data;
  dcoffset_shm_close(d->shm);
  free(d);
  return 0;
}

static const snd_pcm_extplug_callback_t dc_callback = {
  .transfer = dc_transfer,
  .init     = dc_init,
  .close    = dc_close,
};

SND_PCM_PLUGIN_DEFINE_FUNC(dcoffset)
{
  snd_config_iterator_t i, next;
  snd_config_t         *slave    = NULL;
  const char           *shm_name = "default";
  int                   err;

  snd_config_for_each(i, next, conf)
  {
    snd_config_t *n = snd_config_iterator_entry(i);
    const char   *id;
    if (snd_config_get_id(n, &id) < 0)
      continue;
    if (strcmp(id, "comment") == 0 || strcmp(id, "type") == 0 || strcmp(id, "hint") == 0)
      continue;
    if (strcmp(id, "slave") == 0)
    {
      slave = n;
      continue;
    }
    if (strcmp(id, "name") == 0)
    {
      if (snd_config_get_string(n, &shm_name) < 0)
      {
        SNDERR("dcoffset: 'name' must be a string");
        return -EINVAL;
      }
      continue;
    }
    SNDERR("dcoffset: unknown field %s", id);
    return -EINVAL;
  }

  if (!slave)
  {
    SNDERR("dcoffset: no slave defined");
    return -EINVAL;
  }
  if (stream != SND_PCM_STREAM_PLAYBACK)
  {
    SNDERR("dcoffset: playback only (use 'type asym' to route capture elsewhere)");
    return -EINVAL;
  }

  dcoffset_t *d = calloc(1, sizeof(*d));
  if (!d)
    return -ENOMEM;

  d->shm = dcoffset_shm_open(shm_name);
  if (!d->shm)
  {
    err = -errno;
    SNDERR("dcoffset: cannot map shared memory for '%s': %s", shm_name, strerror(errno));
    free(d);
    return err;
  }

  d->ext.version      = SND_PCM_EXTPLUG_VERSION;
  d->ext.name         = "DC offset plugin";
  d->ext.callback     = &dc_callback;
  d->ext.private_data = d;

  err = snd_pcm_extplug_create(&d->ext, name, root, slave, stream, mode);
  if (err < 0)
  {
    dcoffset_shm_close(d->shm);
    free(d);
    return err;
  }

  snd_pcm_extplug_set_param(&d->ext, SND_PCM_EXTPLUG_HW_FORMAT, SND_PCM_FORMAT_FLOAT);
  snd_pcm_extplug_set_slave_param(&d->ext, SND_PCM_EXTPLUG_HW_FORMAT, SND_PCM_FORMAT_FLOAT);

  *pcmp = d->ext.pcm;
  return 0;
}

SND_PCM_PLUGIN_SYMBOL(dcoffset);
