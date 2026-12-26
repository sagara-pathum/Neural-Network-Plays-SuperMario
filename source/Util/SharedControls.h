/**
 * @file SharedControls.h
 * @brief Standalone POSIX Shared Memory and Semaphore module for sharing NES
 *        controller button states between a Python writer process and the C/C++
 *        game loop.
 *
 * Mirrors the architecture of SharedFrameBuffer using a single-producer,
 * single-consumer (SPSC) handshake built from:
 *   - POSIX Shared Memory (`shm_open`, `ftruncate`, `mmap`)
 *   - Two POSIX Named Semaphores (`sem_open`, `sem_wait`, `sem_post`):
 *       * `sem_free`  (initial value 1): slot available for writer
 *       * `sem_ready` (initial value 0): new input state ready for reader
 *
 * Shared memory layout (little-endian, naturally aligned, no padding):
 *   Offset  0..23 : ScHeader (24 bytes)
 *   Offset 24..31 : ScButtonState (8 bytes, indexed by ControllerButton 0..7)
 *   Total size    : 32 bytes  (Python struct format: "<IIIIQ8B")
 *
 * Link with `-lrt -lpthread` when compiling separately on older glibc systems.
 */
#ifndef SHARED_CONTROLS_H
#define SHARED_CONTROLS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <semaphore.h>

#ifdef __cplusplus
#include "../Emulation/Controller.hpp"
extern "C" {
#else
/**
 * Buttons found on a standard NES controller.
 * Matches `enum ControllerButton` in source/Emulation/Controller.hpp.
 */
typedef enum ControllerButton
{
    BUTTON_A      = 0,
    BUTTON_B      = 1,
    BUTTON_SELECT = 2,
    BUTTON_START  = 3,
    BUTTON_UP     = 4,
    BUTTON_DOWN   = 5,
    BUTTON_LEFT   = 6,
    BUTTON_RIGHT  = 7
} ControllerButton;
#endif

/** Number of buttons on a standard NES controller. */
#define SC_BUTTON_COUNT 8u
#define SC_STATE_SIZE   SC_BUTTON_COUNT /* 8 bytes (one uint8_t per button) */

/** Header identification constants. */
#define SC_MAGIC        0x53435431u /* "SCT1" */
#define SC_VERSION      1u

/** Default POSIX IPC object names (must start with '/' and contain no other '/'). */
#define SC_DEFAULT_SHM_NAME       "/smbc_controls"
#define SC_DEFAULT_SEM_FREE_NAME  "/smbc_ctrl_free"
#define SC_DEFAULT_SEM_READY_NAME "/smbc_ctrl_ready"

/** Maximum stored length (including NUL terminator) for POSIX IPC names. */
#define SC_NAME_MAX 128

/**
 * Status codes returned by module functions.
 */
typedef enum ScStatus
{
    SC_OK = 0,
    SC_ERR_INVALID_ARG = -1,
    SC_ERR_SHM_OPEN = -2,
    SC_ERR_FTRUNCATE = -3,
    SC_ERR_MMAP = -4,
    SC_ERR_SEM_OPEN = -5,
    SC_ERR_SEM_OP = -6,
    SC_ERR_WOULD_BLOCK = -7,
    SC_ERR_TIMEOUT = -8,
    SC_ERR_HEADER_MISMATCH = -9
} ScStatus;

/**
 * Fixed 24-byte metadata header placed at the start of the shared memory region.
 */
typedef struct ScHeader
{
    uint32_t magic;        /**< SC_MAGIC ("SCT1"). */
    uint32_t version;      /**< SC_VERSION (1). */
    uint32_t button_count; /**< Number of buttons (8). */
    uint32_t state_size;   /**< Payload size in bytes (8). */
    uint64_t seq;          /**< Monotonic counter incremented on each write. */
} ScHeader;

/**
 * Controller button state payload matching `Controller::buttonStates[8]`.
 * Each entry is normalized to 0 (released) or 1 (pressed), indexed by ControllerButton.
 */
typedef struct ScButtonState
{
    uint8_t button_states[SC_BUTTON_COUNT];
} ScButtonState;

/**
 * Complete 32-byte layout mapped into POSIX shared memory.
 */
typedef struct ScLayout
{
    ScHeader      header;
    ScButtonState state;
} ScLayout;

/**
 * Handle managing one shared controls attachment.
 */
typedef struct SharedControls
{
    int       shm_fd;
    ScLayout* mapping;
    size_t    map_size;
    sem_t*    sem_free;
    sem_t*    sem_ready;
    int       is_owner;
    char      shm_name[SC_NAME_MAX];
    char      sem_free_name[SC_NAME_MAX];
    char      sem_ready_name[SC_NAME_MAX];
} SharedControls;

/**
 * Optional configuration for custom POSIX IPC names.
 * Passing NULL uses SC_DEFAULT_* names.
 */
typedef struct ScConfig
{
    const char* shm_name;
    const char* sem_free_name;
    const char* sem_ready_name;
} ScConfig;

/**
 * Return a human-readable message for an ScStatus value.
 */
const char* sc_status_string(ScStatus status);

/**
 * Clear all button states to released (0).
 */
void sc_clear_state(ScButtonState* state);

/**
 * Set a single button state using the exact ControllerButton enum and bool type.
 * Returns SC_ERR_INVALID_ARG if `state` is NULL or `button` is out of range (0..7).
 */
ScStatus sc_set_button(ScButtonState* state, ControllerButton button, bool pressed);

/**
 * Get a single button state. Returns false if `state` is NULL or `button` is out of range.
 */
bool sc_get_button(const ScButtonState* state, ControllerButton button);

/**
 * Pack button states into an 8-bit mask where bit `(1u << button)` is the button state.
 */
uint8_t sc_pack_bitmask(const ScButtonState* state);

/**
 * Unpack an 8-bit mask into `state` where bit `(1u << button)` sets that button.
 */
void sc_unpack_bitmask(ScButtonState* state, uint8_t mask);

/**
 * Create and initialize the shared controls segment and semaphores (owner side).
 * Removes any stale IPC objects with the same names before recreating them.
 * Both `sc_create()` and `sc_open()` map read/write so either process (C or Python)
 * may act as creator while Python writes and C reads.
 *
 * @param sc     Handle to initialize.
 * @param config Optional custom IPC names, or NULL for defaults.
 */
ScStatus sc_create(SharedControls* sc, const ScConfig* config);

/**
 * Open an existing shared controls segment and semaphores (attacher side).
 * Validates that the mapped region size and ScHeader match expected dimensions.
 *
 * @param sc     Handle to initialize.
 * @param config Optional custom IPC names, or NULL for defaults.
 */
ScStatus sc_open(SharedControls* sc, const ScConfig* config);

/**
 * Unmap shared memory, close file descriptor and semaphores, and reset the handle.
 * If this handle created the objects (`is_owner != 0`), also calls `shm_unlink`
 * and `sem_unlink` so no kernel IPC objects leak.
 */
void sc_close(SharedControls* sc);

/**
 * Explicitly unlink POSIX shared memory and semaphore names without touching
 * an active handle (useful for cleanup after an abnormal crash).
 *
 * @param config Optional custom IPC names, or NULL for defaults.
 */
void sc_unlink(const ScConfig* config);

/**
 * Write a controller state into shared memory (blocking lockstep, for writer/Python).
 * Waits on `sem_free`, writes normalized button states (0/1), increments `seq`,
 * and posts `sem_ready`.
 *
 * @param sc      Initialized handle.
 * @param state   Source button state.
 * @param out_seq Optional pointer receiving the written sequence number.
 */
ScStatus sc_write_state(SharedControls* sc, const ScButtonState* state, uint64_t* out_seq);

/**
 * Non-blocking variant of sc_write_state().
 * Returns SC_ERR_WOULD_BLOCK immediately if the previous state has not been consumed.
 */
ScStatus sc_try_write_state(SharedControls* sc, const ScButtonState* state, uint64_t* out_seq);

/**
 * Timed variant of sc_write_state().
 * Waits up to `timeout_ms` milliseconds; returns SC_ERR_TIMEOUT on expiry.
 */
ScStatus sc_write_state_timeout(SharedControls* sc, const ScButtonState* state, uint32_t timeout_ms, uint64_t* out_seq);

/**
 * Read a controller state from shared memory (blocking lockstep, for C game loop).
 * Waits on `sem_ready`, copies normalized button states (0/1) and `seq`, and posts `sem_free`.
 *
 * @param sc        Initialized handle.
 * @param state_out Destination button state.
 * @param out_seq   Optional pointer receiving the read sequence number.
 */
ScStatus sc_read_state(SharedControls* sc, ScButtonState* state_out, uint64_t* out_seq);

/**
 * Non-blocking variant of sc_read_state().
 * Returns SC_ERR_WOULD_BLOCK immediately (leaving `state_out` unchanged) if no new
 * input state is available.
 */
ScStatus sc_try_read_state(SharedControls* sc, ScButtonState* state_out, uint64_t* out_seq);

/**
 * Timed variant of sc_read_state().
 * Waits up to `timeout_ms` milliseconds; returns SC_ERR_TIMEOUT on expiry
 * (leaving `state_out` unchanged).
 */
ScStatus sc_read_state_timeout(SharedControls* sc, ScButtonState* state_out, uint32_t timeout_ms, uint64_t* out_seq);

#ifdef __cplusplus
}
#endif

#endif /* SHARED_CONTROLS_H */
