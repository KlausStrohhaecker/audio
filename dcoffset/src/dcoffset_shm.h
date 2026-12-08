/* dcoffset_shm.h: shared-memory block through which dcoffset-ctl sets the DC
 * offset that the ALSA "dcoffset" PCM plugin adds to every sample.
 * Used from both C (the plugin) and C++ (the control app). */

#ifndef DCOFFSET_SHM_H
#define DCOFFSET_SHM_H

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define DCOFFSET_SHM_MAGIC 0x46464f44u /* "DOFF" */

typedef struct
{
  uint32_t magic;
  uint32_t offset_bits; /* float, offset in full-scale units (1.0 = FS) */
  uint32_t frames;      /* frames processed by the plugin (wraps), liveness */
  uint32_t reserved;
} dcoffset_shm_t;

/* Maps (creating if needed) /dev/shm/alsa-dcoffset-<name>.
 * Returns NULL and sets errno on failure. */
static inline dcoffset_shm_t *dcoffset_shm_open(const char *name)
{
  char path[256];
  snprintf(path, sizeof(path), "/alsa-dcoffset-%s", name);

  int fd = shm_open(path, O_RDWR | O_CREAT, 0666);
  if (fd < 0)
    return NULL;
  fchmod(fd, 0666); /* not restricted by umask: any user's app may play */

  struct stat st;
  if (fstat(fd, &st) < 0 || ((size_t) st.st_size < sizeof(dcoffset_shm_t) && ftruncate(fd, sizeof(dcoffset_shm_t)) < 0))
  {
    int e = errno;
    close(fd);
    errno = e;
    return NULL;
  }

  void *p = mmap(NULL, sizeof(dcoffset_shm_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED)
    return NULL;

  dcoffset_shm_t *shm = (dcoffset_shm_t *) p;
  if (__atomic_load_n(&shm->magic, __ATOMIC_ACQUIRE) != DCOFFSET_SHM_MAGIC)
    __atomic_store_n(&shm->magic, DCOFFSET_SHM_MAGIC, __ATOMIC_RELEASE); /* fresh block is zero-filled: offset 0.0 */
  return shm;
}

static inline void dcoffset_shm_close(dcoffset_shm_t *shm)
{
  if (shm)
    munmap(shm, sizeof(*shm));
}

static inline float dcoffset_shm_get(const dcoffset_shm_t *shm)
{
  uint32_t bits = __atomic_load_n(&shm->offset_bits, __ATOMIC_RELAXED);
  float    f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

static inline void dcoffset_shm_set(dcoffset_shm_t *shm, float f)
{
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  __atomic_store_n(&shm->offset_bits, bits, __ATOMIC_RELAXED);
}

#endif
