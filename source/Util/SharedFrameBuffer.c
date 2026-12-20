#define _POSIX_C_SOURCE 200809L

#include "SharedFrameBuffer.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define SFB_PERMS 0600

/* Verify binary layout has no unexpected compiler padding. */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(SfbHeader) == 32u, "SfbHeader must be exactly 32 bytes");
_Static_assert(sizeof(SfbLayout) == 32u + SFB_FRAME_SIZE, "SfbLayout must have no padding");
#elif defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(SfbHeader) == 32u, "SfbHeader must be exactly 32 bytes");
static_assert(sizeof(SfbLayout) == 32u + SFB_FRAME_SIZE, "SfbLayout must have no padding");
#endif

static int is_valid_ipc_name(const char* name)
{
    size_t len;
    const char* p;

    if (name == NULL || name[0] != '/' || name[1] == '\0')
    {
        return 0;
    }

    len = strlen(name);
    if (len >= SFB_NAME_MAX)
    {
        return 0;
    }

    for (p = name + 1; *p != '\0'; ++p)
    {
        if (*p == '/')
        {
            return 0;
        }
    }

    return 1;
}

static SfbStatus resolve_names(const SfbConfig* config,
                               char shm_out[SFB_NAME_MAX],
                               char free_out[SFB_NAME_MAX],
                               char ready_out[SFB_NAME_MAX])
{
    const char* shm_name = SFB_DEFAULT_SHM_NAME;
    const char* free_name = SFB_DEFAULT_SEM_FREE_NAME;
    const char* ready_name = SFB_DEFAULT_SEM_READY_NAME;

    if (config != NULL)
    {
        if (config->shm_name != NULL)
        {
            shm_name = config->shm_name;
        }
        if (config->sem_free_name != NULL)
        {
            free_name = config->sem_free_name;
        }
        if (config->sem_ready_name != NULL)
        {
            ready_name = config->sem_ready_name;
        }
    }

    if (!is_valid_ipc_name(shm_name) ||
        !is_valid_ipc_name(free_name) ||
        !is_valid_ipc_name(ready_name))
    {
        return SFB_ERR_INVALID_ARG;
    }

    if (strcmp(free_name, ready_name) == 0)
    {
        return SFB_ERR_INVALID_ARG;
    }

    strncpy(shm_out, shm_name, SFB_NAME_MAX - 1);
    shm_out[SFB_NAME_MAX - 1] = '\0';

    strncpy(free_out, free_name, SFB_NAME_MAX - 1);
    free_out[SFB_NAME_MAX - 1] = '\0';

    strncpy(ready_out, ready_name, SFB_NAME_MAX - 1);
    ready_out[SFB_NAME_MAX - 1] = '\0';

    return SFB_OK;
}

static void reset_handle(SharedFrameBuffer* sfb)
{
    memset(sfb, 0, sizeof(*sfb));
    sfb->shm_fd = -1;
    sfb->mapping = NULL;
    sfb->sem_free = SEM_FAILED;
    sfb->sem_ready = SEM_FAILED;
}

static int is_handle_ready(const SharedFrameBuffer* sfb)
{
    return (sfb != NULL &&
            sfb->mapping != NULL &&
            sfb->sem_free != NULL && sfb->sem_free != SEM_FAILED &&
            sfb->sem_ready != NULL && sfb->sem_ready != SEM_FAILED);
}

static SfbStatus wait_sem(sem_t* sem)
{
    while (sem_wait(sem) == -1)
    {
        if (errno != EINTR)
        {
            return SFB_ERR_SEM_OP;
        }
    }
    return SFB_OK;
}

static SfbStatus try_wait_sem(sem_t* sem)
{
    while (sem_trywait(sem) == -1)
    {
        if (errno == EINTR)
        {
            continue;
        }
        if (errno == EAGAIN)
        {
            return SFB_ERR_WOULD_BLOCK;
        }
        return SFB_ERR_SEM_OP;
    }
    return SFB_OK;
}

static SfbStatus timed_wait_sem(sem_t* sem, uint32_t timeout_ms)
{
    struct timespec deadline;

    if (clock_gettime(CLOCK_REALTIME, &deadline) == -1)
    {
        return SFB_ERR_SEM_OP;
    }

    deadline.tv_sec += (time_t)(timeout_ms / 1000u);
    deadline.tv_nsec += (long)(timeout_ms % 1000u) * 1000000L;
    if (deadline.tv_nsec >= 1000000000L)
    {
        deadline.tv_sec += 1;
        deadline.tv_nsec -= 1000000000L;
    }

    while (sem_timedwait(sem, &deadline) == -1)
    {
        if (errno == EINTR)
        {
            continue;
        }
        if (errno == ETIMEDOUT)
        {
            return SFB_ERR_TIMEOUT;
        }
        return SFB_ERR_SEM_OP;
    }
    return SFB_OK;
}

static SfbStatus validate_header(const SfbHeader* header)
{
    if (header->magic != SFB_MAGIC ||
        header->version != SFB_VERSION ||
        header->width != SFB_WIDTH ||
        header->height != SFB_HEIGHT ||
        header->bytes_per_pixel != SFB_BYTES_PER_PIXEL ||
        header->frame_size != SFB_FRAME_SIZE)
    {
        return SFB_ERR_HEADER_MISMATCH;
    }
    return SFB_OK;
}

static SfbStatus commit_gray_write(SharedFrameBuffer* sfb,
                                   const uint8_t* gray_pixels,
                                   const uint32_t* argb_pixels,
                                   uint64_t* out_frame_id)
{
    uint64_t next_id;

    if (gray_pixels != NULL)
    {
        memcpy(sfb->mapping->pixels, gray_pixels, SFB_FRAME_SIZE);
    }
    else
    {
        sfb_argb8888_to_grayscale(argb_pixels, sfb->mapping->pixels, SFB_PIXEL_COUNT);
    }

    next_id = sfb->mapping->header.frame_id + 1u;
    sfb->mapping->header.frame_id = next_id;

    if (out_frame_id != NULL)
    {
        *out_frame_id = next_id;
    }

    if (sem_post(sfb->sem_ready) == -1)
    {
        return SFB_ERR_SEM_OP;
    }

    return SFB_OK;
}

static SfbStatus finish_read(SharedFrameBuffer* sfb, uint8_t* gray_out, uint64_t* out_frame_id)
{
    uint64_t frame_id;

    memcpy(gray_out, sfb->mapping->pixels, SFB_FRAME_SIZE);
    frame_id = sfb->mapping->header.frame_id;

    if (out_frame_id != NULL)
    {
        *out_frame_id = frame_id;
    }

    if (sem_post(sfb->sem_free) == -1)
    {
        return SFB_ERR_SEM_OP;
    }

    return SFB_OK;
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                */
/* ------------------------------------------------------------------------- */

const char* sfb_status_string(SfbStatus status)
{
    switch (status)
    {
    case SFB_OK:
        return "OK";
    case SFB_ERR_INVALID_ARG:
        return "Invalid argument";
    case SFB_ERR_SHM_OPEN:
        return "shm_open failed";
    case SFB_ERR_FTRUNCATE:
        return "ftruncate failed";
    case SFB_ERR_MMAP:
        return "mmap failed";
    case SFB_ERR_SEM_OPEN:
        return "sem_open failed";
    case SFB_ERR_SEM_OP:
        return "Semaphore operation failed";
    case SFB_ERR_WOULD_BLOCK:
        return "Operation would block";
    case SFB_ERR_TIMEOUT:
        return "Operation timed out";
    case SFB_ERR_HEADER_MISMATCH:
        return "Shared memory header mismatch";
    default:
        return "Unknown status";
    }
}

void sfb_argb8888_to_grayscale(const uint32_t* argb_src, uint8_t* gray_dst, size_t pixel_count)
{
    size_t i;

    if (argb_src == NULL || gray_dst == NULL)
    {
        return;
    }

    for (i = 0; i < pixel_count; ++i)
    {
        uint32_t pixel = argb_src[i];
        uint32_t r = (pixel >> 16) & 0xFFu;
        uint32_t g = (pixel >> 8) & 0xFFu;
        uint32_t b = pixel & 0xFFu;
        gray_dst[i] = (uint8_t)((77u * r + 150u * g + 29u * b + 128u) >> 8);
    }
}

SfbStatus sfb_create(SharedFrameBuffer* sfb, const SfbConfig* config)
{
    SfbStatus status;
    void* addr;

    if (sfb == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    reset_handle(sfb);

    status = resolve_names(config, sfb->shm_name, sfb->sem_free_name, sfb->sem_ready_name);
    if (status != SFB_OK)
    {
        return status;
    }

    /* Mark owner early so sfb_close() cleans up any objects created before a failure. */
    sfb->is_owner = 1;
    sfb->map_size = sizeof(SfbLayout);

    /* Remove stale IPC objects left behind by a previous crashed run. */
    shm_unlink(sfb->shm_name);
    sem_unlink(sfb->sem_free_name);
    sem_unlink(sfb->sem_ready_name);

    sfb->shm_fd = shm_open(sfb->shm_name, O_CREAT | O_EXCL | O_RDWR, SFB_PERMS);
    if (sfb->shm_fd == -1)
    {
        sfb_close(sfb);
        return SFB_ERR_SHM_OPEN;
    }

    if (ftruncate(sfb->shm_fd, (off_t)sfb->map_size) == -1)
    {
        sfb_close(sfb);
        return SFB_ERR_FTRUNCATE;
    }

    addr = mmap(NULL, sfb->map_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfb->shm_fd, 0);
    if (addr == MAP_FAILED)
    {
        sfb_close(sfb);
        return SFB_ERR_MMAP;
    }
    sfb->mapping = (SfbLayout*)addr;

    memset(sfb->mapping, 0, sfb->map_size);
    sfb->mapping->header.magic = SFB_MAGIC;
    sfb->mapping->header.version = SFB_VERSION;
    sfb->mapping->header.width = SFB_WIDTH;
    sfb->mapping->header.height = SFB_HEIGHT;
    sfb->mapping->header.bytes_per_pixel = SFB_BYTES_PER_PIXEL;
    sfb->mapping->header.frame_size = SFB_FRAME_SIZE;
    sfb->mapping->header.frame_id = 0u;

    sfb->sem_free = sem_open(sfb->sem_free_name, O_CREAT | O_EXCL, SFB_PERMS, 1u);
    if (sfb->sem_free == SEM_FAILED)
    {
        sfb_close(sfb);
        return SFB_ERR_SEM_OPEN;
    }

    sfb->sem_ready = sem_open(sfb->sem_ready_name, O_CREAT | O_EXCL, SFB_PERMS, 0u);
    if (sfb->sem_ready == SEM_FAILED)
    {
        sfb_close(sfb);
        return SFB_ERR_SEM_OPEN;
    }

    return SFB_OK;
}

SfbStatus sfb_open(SharedFrameBuffer* sfb, const SfbConfig* config)
{
    SfbStatus status;
    struct stat st;
    void* addr;

    if (sfb == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    reset_handle(sfb);

    status = resolve_names(config, sfb->shm_name, sfb->sem_free_name, sfb->sem_ready_name);
    if (status != SFB_OK)
    {
        return status;
    }

    sfb->is_owner = 0;
    sfb->map_size = sizeof(SfbLayout);

    sfb->shm_fd = shm_open(sfb->shm_name, O_RDONLY, 0);
    if (sfb->shm_fd == -1)
    {
        sfb_close(sfb);
        return SFB_ERR_SHM_OPEN;
    }

    if (fstat(sfb->shm_fd, &st) == -1 || (size_t)st.st_size < sfb->map_size)
    {
        sfb_close(sfb);
        return SFB_ERR_HEADER_MISMATCH;
    }

    addr = mmap(NULL, sfb->map_size, PROT_READ, MAP_SHARED, sfb->shm_fd, 0);
    if (addr == MAP_FAILED)
    {
        sfb_close(sfb);
        return SFB_ERR_MMAP;
    }
    sfb->mapping = (SfbLayout*)addr;

    status = validate_header(&sfb->mapping->header);
    if (status != SFB_OK)
    {
        sfb_close(sfb);
        return status;
    }

    sfb->sem_free = sem_open(sfb->sem_free_name, 0);
    if (sfb->sem_free == SEM_FAILED)
    {
        sfb_close(sfb);
        return SFB_ERR_SEM_OPEN;
    }

    sfb->sem_ready = sem_open(sfb->sem_ready_name, 0);
    if (sfb->sem_ready == SEM_FAILED)
    {
        sfb_close(sfb);
        return SFB_ERR_SEM_OPEN;
    }

    return SFB_OK;
}

void sfb_close(SharedFrameBuffer* sfb)
{
    if (sfb == NULL)
    {
        return;
    }

    if (sfb->mapping != NULL && sfb->map_size > 0)
    {
        munmap(sfb->mapping, sfb->map_size);
    }

    if (sfb->shm_fd >= 0)
    {
        close(sfb->shm_fd);
    }

    if (sfb->sem_free != NULL && sfb->sem_free != SEM_FAILED)
    {
        sem_close(sfb->sem_free);
    }

    if (sfb->sem_ready != NULL && sfb->sem_ready != SEM_FAILED)
    {
        sem_close(sfb->sem_ready);
    }

    if (sfb->is_owner)
    {
        if (sfb->shm_name[0] != '\0')
        {
            shm_unlink(sfb->shm_name);
        }
        if (sfb->sem_free_name[0] != '\0')
        {
            sem_unlink(sfb->sem_free_name);
        }
        if (sfb->sem_ready_name[0] != '\0')
        {
            sem_unlink(sfb->sem_ready_name);
        }
    }

    reset_handle(sfb);
}

void sfb_unlink(const SfbConfig* config)
{
    char shm_name[SFB_NAME_MAX];
    char free_name[SFB_NAME_MAX];
    char ready_name[SFB_NAME_MAX];

    if (resolve_names(config, shm_name, free_name, ready_name) != SFB_OK)
    {
        return;
    }

    shm_unlink(shm_name);
    sem_unlink(free_name);
    sem_unlink(ready_name);
}

SfbStatus sfb_write_frame(SharedFrameBuffer* sfb, const uint8_t* gray_pixels, uint64_t* out_frame_id)
{
    SfbStatus status;

    if (!is_handle_ready(sfb) || !sfb->is_owner || gray_pixels == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    status = wait_sem(sfb->sem_free);
    if (status != SFB_OK)
    {
        return status;
    }

    return commit_gray_write(sfb, gray_pixels, NULL, out_frame_id);
}

SfbStatus sfb_try_write_frame(SharedFrameBuffer* sfb, const uint8_t* gray_pixels, uint64_t* out_frame_id)
{
    SfbStatus status;

    if (!is_handle_ready(sfb) || !sfb->is_owner || gray_pixels == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    status = try_wait_sem(sfb->sem_free);
    if (status != SFB_OK)
    {
        return status;
    }

    return commit_gray_write(sfb, gray_pixels, NULL, out_frame_id);
}

SfbStatus sfb_write_argb_frame(SharedFrameBuffer* sfb, const uint32_t* argb_pixels, uint64_t* out_frame_id)
{
    SfbStatus status;

    if (!is_handle_ready(sfb) || !sfb->is_owner || argb_pixels == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    status = wait_sem(sfb->sem_free);
    if (status != SFB_OK)
    {
        return status;
    }

    return commit_gray_write(sfb, NULL, argb_pixels, out_frame_id);
}

SfbStatus sfb_try_write_argb_frame(SharedFrameBuffer* sfb, const uint32_t* argb_pixels, uint64_t* out_frame_id)
{
    SfbStatus status;

    if (!is_handle_ready(sfb) || !sfb->is_owner || argb_pixels == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    status = try_wait_sem(sfb->sem_free);
    if (status != SFB_OK)
    {
        return status;
    }

    return commit_gray_write(sfb, NULL, argb_pixels, out_frame_id);
}

SfbStatus sfb_read_frame(SharedFrameBuffer* sfb, uint8_t* gray_out, uint64_t* out_frame_id)
{
    SfbStatus status;

    if (!is_handle_ready(sfb) || gray_out == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    status = wait_sem(sfb->sem_ready);
    if (status != SFB_OK)
    {
        return status;
    }

    return finish_read(sfb, gray_out, out_frame_id);
}

SfbStatus sfb_try_read_frame(SharedFrameBuffer* sfb, uint8_t* gray_out, uint64_t* out_frame_id)
{
    SfbStatus status;

    if (!is_handle_ready(sfb) || gray_out == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    status = try_wait_sem(sfb->sem_ready);
    if (status != SFB_OK)
    {
        return status;
    }

    return finish_read(sfb, gray_out, out_frame_id);
}

SfbStatus sfb_read_frame_timeout(SharedFrameBuffer* sfb, uint8_t* gray_out, uint32_t timeout_ms, uint64_t* out_frame_id)
{
    SfbStatus status;

    if (!is_handle_ready(sfb) || gray_out == NULL)
    {
        return SFB_ERR_INVALID_ARG;
    }

    status = timed_wait_sem(sfb->sem_ready, timeout_ms);
    if (status != SFB_OK)
    {
        return status;
    }

    return finish_read(sfb, gray_out, out_frame_id);
}
