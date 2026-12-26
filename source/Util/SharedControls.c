#define _POSIX_C_SOURCE 200809L

#include "SharedControls.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define SC_PERMS 0600

/* Verify binary layout has no unexpected compiler padding. */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ScHeader) == 24u, "ScHeader must be exactly 24 bytes");
_Static_assert(sizeof(ScButtonState) == 8u, "ScButtonState must be exactly 8 bytes");
_Static_assert(sizeof(ScLayout) == 32u, "ScLayout must be exactly 32 bytes with no padding");
#elif defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(ScHeader) == 24u, "ScHeader must be exactly 24 bytes");
static_assert(sizeof(ScButtonState) == 8u, "ScButtonState must be exactly 8 bytes");
static_assert(sizeof(ScLayout) == 32u, "ScLayout must be exactly 32 bytes with no padding");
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
    if (len >= SC_NAME_MAX)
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

static ScStatus resolve_names(const ScConfig* config,
                              char shm_out[SC_NAME_MAX],
                              char free_out[SC_NAME_MAX],
                              char ready_out[SC_NAME_MAX])
{
    const char* shm_name = SC_DEFAULT_SHM_NAME;
    const char* free_name = SC_DEFAULT_SEM_FREE_NAME;
    const char* ready_name = SC_DEFAULT_SEM_READY_NAME;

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
        return SC_ERR_INVALID_ARG;
    }

    if (strcmp(free_name, ready_name) == 0)
    {
        return SC_ERR_INVALID_ARG;
    }

    strncpy(shm_out, shm_name, SC_NAME_MAX - 1);
    shm_out[SC_NAME_MAX - 1] = '\0';

    strncpy(free_out, free_name, SC_NAME_MAX - 1);
    free_out[SC_NAME_MAX - 1] = '\0';

    strncpy(ready_out, ready_name, SC_NAME_MAX - 1);
    ready_out[SC_NAME_MAX - 1] = '\0';

    return SC_OK;
}

static void reset_handle(SharedControls* sc)
{
    memset(sc, 0, sizeof(*sc));
    sc->shm_fd = -1;
    sc->mapping = NULL;
    sc->sem_free = SEM_FAILED;
    sc->sem_ready = SEM_FAILED;
}

static int is_handle_ready(const SharedControls* sc)
{
    return (sc != NULL &&
            sc->mapping != NULL &&
            sc->sem_free != NULL && sc->sem_free != SEM_FAILED &&
            sc->sem_ready != NULL && sc->sem_ready != SEM_FAILED);
}

static ScStatus wait_sem(sem_t* sem)
{
    while (sem_wait(sem) == -1)
    {
        if (errno != EINTR)
        {
            return SC_ERR_SEM_OP;
        }
    }
    return SC_OK;
}

static ScStatus try_wait_sem(sem_t* sem)
{
    while (sem_trywait(sem) == -1)
    {
        if (errno == EINTR)
        {
            continue;
        }
        if (errno == EAGAIN)
        {
            return SC_ERR_WOULD_BLOCK;
        }
        return SC_ERR_SEM_OP;
    }
    return SC_OK;
}

static ScStatus timed_wait_sem(sem_t* sem, uint32_t timeout_ms)
{
    struct timespec deadline;

    if (clock_gettime(CLOCK_REALTIME, &deadline) == -1)
    {
        return SC_ERR_SEM_OP;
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
            return SC_ERR_TIMEOUT;
        }
        return SC_ERR_SEM_OP;
    }
    return SC_OK;
}

static ScStatus validate_header(const ScHeader* header)
{
    if (header->magic != SC_MAGIC ||
        header->version != SC_VERSION ||
        header->button_count != SC_BUTTON_COUNT ||
        header->state_size != SC_STATE_SIZE)
    {
        return SC_ERR_HEADER_MISMATCH;
    }
    return SC_OK;
}

static void copy_normalized_state(uint8_t dst[SC_BUTTON_COUNT], const uint8_t src[SC_BUTTON_COUNT])
{
    size_t i;

    for (i = 0; i < SC_BUTTON_COUNT; ++i)
    {
        dst[i] = src[i] ? 1u : 0u;
    }
}

static ScStatus commit_write(SharedControls* sc, const ScButtonState* state, uint64_t* out_seq)
{
    uint64_t next_seq;

    copy_normalized_state(sc->mapping->state.button_states, state->button_states);
    next_seq = sc->mapping->header.seq + 1u;
    sc->mapping->header.seq = next_seq;

    if (out_seq != NULL)
    {
        *out_seq = next_seq;
    }

    if (sem_post(sc->sem_ready) == -1)
    {
        return SC_ERR_SEM_OP;
    }

    return SC_OK;
}

static ScStatus finish_read(SharedControls* sc, ScButtonState* state_out, uint64_t* out_seq)
{
    uint64_t seq;

    copy_normalized_state(state_out->button_states, sc->mapping->state.button_states);
    seq = sc->mapping->header.seq;

    if (out_seq != NULL)
    {
        *out_seq = seq;
    }

    if (sem_post(sc->sem_free) == -1)
    {
        return SC_ERR_SEM_OP;
    }

    return SC_OK;
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                */
/* ------------------------------------------------------------------------- */

const char* sc_status_string(ScStatus status)
{
    switch (status)
    {
    case SC_OK:
        return "OK";
    case SC_ERR_INVALID_ARG:
        return "Invalid argument";
    case SC_ERR_SHM_OPEN:
        return "shm_open failed";
    case SC_ERR_FTRUNCATE:
        return "ftruncate failed";
    case SC_ERR_MMAP:
        return "mmap failed";
    case SC_ERR_SEM_OPEN:
        return "sem_open failed";
    case SC_ERR_SEM_OP:
        return "Semaphore operation failed";
    case SC_ERR_WOULD_BLOCK:
        return "Operation would block";
    case SC_ERR_TIMEOUT:
        return "Operation timed out";
    case SC_ERR_HEADER_MISMATCH:
        return "Shared memory header mismatch";
    default:
        return "Unknown status";
    }
}

void sc_clear_state(ScButtonState* state)
{
    if (state == NULL)
    {
        return;
    }
    memset(state->button_states, 0, sizeof(state->button_states));
}

ScStatus sc_set_button(ScButtonState* state, ControllerButton button, bool pressed)
{
    int idx = (int)button;

    if (state == NULL || idx < 0 || idx >= (int)SC_BUTTON_COUNT)
    {
        return SC_ERR_INVALID_ARG;
    }

    state->button_states[idx] = pressed ? 1u : 0u;
    return SC_OK;
}

bool sc_get_button(const ScButtonState* state, ControllerButton button)
{
    int idx = (int)button;

    if (state == NULL || idx < 0 || idx >= (int)SC_BUTTON_COUNT)
    {
        return false;
    }

    return state->button_states[idx] != 0u;
}

uint8_t sc_pack_bitmask(const ScButtonState* state)
{
    uint8_t mask = 0u;
    size_t i;

    if (state == NULL)
    {
        return 0u;
    }

    for (i = 0; i < SC_BUTTON_COUNT; ++i)
    {
        if (state->button_states[i] != 0u)
        {
            mask |= (uint8_t)(1u << i);
        }
    }

    return mask;
}

void sc_unpack_bitmask(ScButtonState* state, uint8_t mask)
{
    size_t i;

    if (state == NULL)
    {
        return;
    }

    for (i = 0; i < SC_BUTTON_COUNT; ++i)
    {
        state->button_states[i] = ((mask & (uint8_t)(1u << i)) != 0u) ? 1u : 0u;
    }
}

ScStatus sc_create(SharedControls* sc, const ScConfig* config)
{
    ScStatus status;
    void* addr;

    if (sc == NULL)
    {
        return SC_ERR_INVALID_ARG;
    }

    reset_handle(sc);

    status = resolve_names(config, sc->shm_name, sc->sem_free_name, sc->sem_ready_name);
    if (status != SC_OK)
    {
        return status;
    }

    /* Mark owner early so sc_close() cleans up any objects created before a failure. */
    sc->is_owner = 1;
    sc->map_size = sizeof(ScLayout);

    /* Remove stale IPC objects left behind by a previous crashed run. */
    shm_unlink(sc->shm_name);
    sem_unlink(sc->sem_free_name);
    sem_unlink(sc->sem_ready_name);

    sc->shm_fd = shm_open(sc->shm_name, O_CREAT | O_EXCL | O_RDWR, SC_PERMS);
    if (sc->shm_fd == -1)
    {
        sc_close(sc);
        return SC_ERR_SHM_OPEN;
    }

    if (ftruncate(sc->shm_fd, (off_t)sc->map_size) == -1)
    {
        sc_close(sc);
        return SC_ERR_FTRUNCATE;
    }

    addr = mmap(NULL, sc->map_size, PROT_READ | PROT_WRITE, MAP_SHARED, sc->shm_fd, 0);
    if (addr == MAP_FAILED)
    {
        sc_close(sc);
        return SC_ERR_MMAP;
    }
    sc->mapping = (ScLayout*)addr;

    memset(sc->mapping, 0, sc->map_size);
    sc->mapping->header.magic = SC_MAGIC;
    sc->mapping->header.version = SC_VERSION;
    sc->mapping->header.button_count = SC_BUTTON_COUNT;
    sc->mapping->header.state_size = SC_STATE_SIZE;
    sc->mapping->header.seq = 0u;

    sc->sem_free = sem_open(sc->sem_free_name, O_CREAT | O_EXCL, SC_PERMS, 1u);
    if (sc->sem_free == SEM_FAILED)
    {
        sc_close(sc);
        return SC_ERR_SEM_OPEN;
    }

    sc->sem_ready = sem_open(sc->sem_ready_name, O_CREAT | O_EXCL, SC_PERMS, 0u);
    if (sc->sem_ready == SEM_FAILED)
    {
        sc_close(sc);
        return SC_ERR_SEM_OPEN;
    }

    return SC_OK;
}

ScStatus sc_open(SharedControls* sc, const ScConfig* config)
{
    ScStatus status;
    struct stat st;
    void* addr;

    if (sc == NULL)
    {
        return SC_ERR_INVALID_ARG;
    }

    reset_handle(sc);

    status = resolve_names(config, sc->shm_name, sc->sem_free_name, sc->sem_ready_name);
    if (status != SC_OK)
    {
        return status;
    }

    sc->is_owner = 0;
    sc->map_size = sizeof(ScLayout);

    sc->shm_fd = shm_open(sc->shm_name, O_RDWR, 0);
    if (sc->shm_fd == -1)
    {
        sc_close(sc);
        return SC_ERR_SHM_OPEN;
    }

    if (fstat(sc->shm_fd, &st) == -1 || (size_t)st.st_size < sc->map_size)
    {
        sc_close(sc);
        return SC_ERR_HEADER_MISMATCH;
    }

    addr = mmap(NULL, sc->map_size, PROT_READ | PROT_WRITE, MAP_SHARED, sc->shm_fd, 0);
    if (addr == MAP_FAILED)
    {
        sc_close(sc);
        return SC_ERR_MMAP;
    }
    sc->mapping = (ScLayout*)addr;

    status = validate_header(&sc->mapping->header);
    if (status != SC_OK)
    {
        sc_close(sc);
        return status;
    }

    sc->sem_free = sem_open(sc->sem_free_name, 0);
    if (sc->sem_free == SEM_FAILED)
    {
        sc_close(sc);
        return SC_ERR_SEM_OPEN;
    }

    sc->sem_ready = sem_open(sc->sem_ready_name, 0);
    if (sc->sem_ready == SEM_FAILED)
    {
        sc_close(sc);
        return SC_ERR_SEM_OPEN;
    }

    return SC_OK;
}

void sc_close(SharedControls* sc)
{
    if (sc == NULL)
    {
        return;
    }

    if (sc->mapping != NULL && sc->map_size > 0)
    {
        munmap(sc->mapping, sc->map_size);
    }

    if (sc->shm_fd >= 0)
    {
        close(sc->shm_fd);
    }

    if (sc->sem_free != NULL && sc->sem_free != SEM_FAILED)
    {
        sem_close(sc->sem_free);
    }

    if (sc->sem_ready != NULL && sc->sem_ready != SEM_FAILED)
    {
        sem_close(sc->sem_ready);
    }

    if (sc->is_owner)
    {
        if (sc->shm_name[0] != '\0')
        {
            shm_unlink(sc->shm_name);
        }
        if (sc->sem_free_name[0] != '\0')
        {
            sem_unlink(sc->sem_free_name);
        }
        if (sc->sem_ready_name[0] != '\0')
        {
            sem_unlink(sc->sem_ready_name);
        }
    }

    reset_handle(sc);
}

void sc_unlink(const ScConfig* config)
{
    char shm_name[SC_NAME_MAX];
    char free_name[SC_NAME_MAX];
    char ready_name[SC_NAME_MAX];

    if (resolve_names(config, shm_name, free_name, ready_name) != SC_OK)
    {
        return;
    }

    shm_unlink(shm_name);
    sem_unlink(free_name);
    sem_unlink(ready_name);
}

ScStatus sc_write_state(SharedControls* sc, const ScButtonState* state, uint64_t* out_seq)
{
    ScStatus status;

    if (!is_handle_ready(sc) || state == NULL)
    {
        return SC_ERR_INVALID_ARG;
    }

    status = wait_sem(sc->sem_free);
    if (status != SC_OK)
    {
        return status;
    }

    return commit_write(sc, state, out_seq);
}

ScStatus sc_try_write_state(SharedControls* sc, const ScButtonState* state, uint64_t* out_seq)
{
    ScStatus status;

    if (!is_handle_ready(sc) || state == NULL)
    {
        return SC_ERR_INVALID_ARG;
    }

    status = try_wait_sem(sc->sem_free);
    if (status != SC_OK)
    {
        return status;
    }

    return commit_write(sc, state, out_seq);
}

ScStatus sc_write_state_timeout(SharedControls* sc, const ScButtonState* state, uint32_t timeout_ms, uint64_t* out_seq)
{
    ScStatus status;

    if (!is_handle_ready(sc) || state == NULL)
    {
        return SC_ERR_INVALID_ARG;
    }

    status = timed_wait_sem(sc->sem_free, timeout_ms);
    if (status != SC_OK)
    {
        return status;
    }

    return commit_write(sc, state, out_seq);
}

ScStatus sc_read_state(SharedControls* sc, ScButtonState* state_out, uint64_t* out_seq)
{
    ScStatus status;

    if (!is_handle_ready(sc) || state_out == NULL)
    {
        return SC_ERR_INVALID_ARG;
    }

    status = wait_sem(sc->sem_ready);
    if (status != SC_OK)
    {
        return status;
    }

    return finish_read(sc, state_out, out_seq);
}

ScStatus sc_try_read_state(SharedControls* sc, ScButtonState* state_out, uint64_t* out_seq)
{
    ScStatus status;

    if (!is_handle_ready(sc) || state_out == NULL)
    {
        return SC_ERR_INVALID_ARG;
    }

    status = try_wait_sem(sc->sem_ready);
    if (status != SC_OK)
    {
        return status;
    }

    return finish_read(sc, state_out, out_seq);
}

ScStatus sc_read_state_timeout(SharedControls* sc, ScButtonState* state_out, uint32_t timeout_ms, uint64_t* out_seq)
{
    ScStatus status;

    if (!is_handle_ready(sc) || state_out == NULL)
    {
        return SC_ERR_INVALID_ARG;
    }

    status = timed_wait_sem(sc->sem_ready, timeout_ms);
    if (status != SC_OK)
    {
        return status;
    }

    return finish_read(sc, state_out, out_seq);
}
