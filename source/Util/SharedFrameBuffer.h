/**
 * @file SharedFrameBuffer.h
 * @brief Standalone POSIX Shared Memory and Semaphore module for sharing
 *        256x240 8-bit grayscale NES framebuffers across processes.
 *
 * Uses a single-producer, single-consumer (SPSC) handshake built from:
 *   - POSIX Shared Memory (`shm_open`, `ftruncate`, `mmap`)
 *   - Two POSIX Named Semaphores (`sem_open`, `sem_wait`, `sem_post`):
 *       * `sem_free`  (initial value 1): slot available for writer
 *       * `sem_ready` (initial value 0): new frame ready for reader
 *
 * Shared memory layout (little-endian, naturally aligned, no padding):
 *   Offset  0..31 : SfbHeader (32 bytes)
 *   Offset 32..   : uint8_t pixels[256 * 240] (61,440 bytes)
 *   Total size    : 61,472 bytes
 *
 * Link with `-lrt -lpthread` when compiling separately on older glibc systems.
 */
#ifndef SHARED_FRAME_BUFFER_H
#define SHARED_FRAME_BUFFER_H

#include <stddef.h>
#include <stdint.h>
#include <semaphore.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Frame dimensions matching RENDER_WIDTH / RENDER_HEIGHT in Constants.hpp. */
#define SFB_WIDTH           256u
#define SFB_HEIGHT          240u
#define SFB_PIXEL_COUNT     (SFB_WIDTH * SFB_HEIGHT)          /* 61,440 pixels */
#define SFB_BYTES_PER_PIXEL 1u                                /* 8-bit grayscale */
#define SFB_FRAME_SIZE      (SFB_PIXEL_COUNT * SFB_BYTES_PER_PIXEL) /* 61,440 bytes */

/** Header identification constants. */
#define SFB_MAGIC           0x53464231u /* "SFB1" */
#define SFB_VERSION         1u

/** Default POSIX IPC object names (must start with '/' and contain no other '/'). */
#define SFB_DEFAULT_SHM_NAME       "/smbc_framebuffer"
#define SFB_DEFAULT_SEM_FREE_NAME  "/smbc_fb_free"
#define SFB_DEFAULT_SEM_READY_NAME "/smbc_fb_ready"

/** Maximum stored length (including NUL terminator) for POSIX IPC names. */
#define SFB_NAME_MAX 128

/**
 * Status codes returned by module functions.
 */
typedef enum SfbStatus
{
    SFB_OK = 0,
    SFB_ERR_INVALID_ARG = -1,
    SFB_ERR_SHM_OPEN = -2,
    SFB_ERR_FTRUNCATE = -3,
    SFB_ERR_MMAP = -4,
    SFB_ERR_SEM_OPEN = -5,
    SFB_ERR_SEM_OP = -6,
    SFB_ERR_WOULD_BLOCK = -7,
    SFB_ERR_TIMEOUT = -8,
    SFB_ERR_HEADER_MISMATCH = -9
} SfbStatus;

/**
 * Fixed 32-byte metadata header placed at the start of the shared memory region.
 */
typedef struct SfbHeader
{
    uint32_t magic;           /**< SFB_MAGIC ("SFB1"). */
    uint32_t version;         /**< SFB_VERSION (1). */
    uint32_t width;           /**< Frame width in pixels (256). */
    uint32_t height;          /**< Frame height in pixels (240). */
    uint32_t bytes_per_pixel; /**< Bytes per pixel (1 for uint8_t grayscale). */
    uint32_t frame_size;      /**< Pixel payload size in bytes (61,440). */
    uint64_t frame_id;        /**< Monotonic counter incremented on each write. */
} SfbHeader;

/**
 * Complete layout mapped into POSIX shared memory.
 */
typedef struct SfbLayout
{
    SfbHeader header;
    uint8_t   pixels[SFB_FRAME_SIZE];
} SfbLayout;

/**
 * Opaque-style handle managing one shared framebuffer attachment.
 */
typedef struct SharedFrameBuffer
{
    int        shm_fd;
    SfbLayout* mapping;
    size_t     map_size;
    sem_t*     sem_free;
    sem_t*     sem_ready;
    int        is_owner;
    char       shm_name[SFB_NAME_MAX];
    char       sem_free_name[SFB_NAME_MAX];
    char       sem_ready_name[SFB_NAME_MAX];
} SharedFrameBuffer;

/**
 * Optional configuration for custom POSIX IPC names.
 * Passing NULL uses SFB_DEFAULT_* names.
 */
typedef struct SfbConfig
{
    const char* shm_name;
    const char* sem_free_name;
    const char* sem_ready_name;
} SfbConfig;

/**
 * Return a human-readable message for an SfbStatus value.
 */
const char* sfb_status_string(SfbStatus status);

/**
 * Convert an ARGB8888 pixel array (as produced by PPU::render) into 8-bit grayscale
 * using integer ITU-R BT.601 luma weights: Y = (77*R + 150*G + 29*B + 128) >> 8.
 * Alpha bits are ignored (safe even when background clear omits 0xFF alpha).
 */
void sfb_argb8888_to_grayscale(const uint32_t* argb_src, uint8_t* gray_dst, size_t pixel_count);

/**
 * Create and initialize the shared framebuffer and semaphores (producer/owner side).
 * Removes any stale IPC objects with the same names before recreating them.
 *
 * @param sfb    Handle to initialize.
 * @param config Optional custom IPC names, or NULL for defaults.
 */
SfbStatus sfb_create(SharedFrameBuffer* sfb, const SfbConfig* config);

/**
 * Open an existing shared framebuffer and semaphores (consumer side).
 * Validates that the mapped region size and SfbHeader match expected dimensions.
 *
 * @param sfb    Handle to initialize.
 * @param config Optional custom IPC names, or NULL for defaults.
 */
SfbStatus sfb_open(SharedFrameBuffer* sfb, const SfbConfig* config);

/**
 * Unmap shared memory, close file descriptor and semaphores, and reset the handle.
 * If this handle created the objects (`is_owner != 0`), also calls `shm_unlink`
 * and `sem_unlink` so no kernel IPC objects leak.
 */
void sfb_close(SharedFrameBuffer* sfb);

/**
 * Explicitly unlink POSIX shared memory and semaphore names without touching
 * an active handle (useful for cleanup after an abnormal crash).
 *
 * @param config Optional custom IPC names, or NULL for defaults.
 */
void sfb_unlink(const SfbConfig* config);

/**
 * Write a 256x240 grayscale frame into shared memory (blocking lockstep).
 * Waits on `sem_free`, copies pixels, increments `frame_id`, posts `sem_ready`.
 *
 * @param sfb          Initialized handle.
 * @param gray_pixels  Source buffer of at least SFB_FRAME_SIZE bytes.
 * @param out_frame_id Optional pointer receiving the written frame_id.
 */
SfbStatus sfb_write_frame(SharedFrameBuffer* sfb, const uint8_t* gray_pixels, uint64_t* out_frame_id);

/**
 * Non-blocking variant of sfb_write_frame().
 * Returns SFB_ERR_WOULD_BLOCK immediately if the previous frame has not been consumed.
 */
SfbStatus sfb_try_write_frame(SharedFrameBuffer* sfb, const uint8_t* gray_pixels, uint64_t* out_frame_id);

/**
 * Convert an ARGB8888 buffer (e.g. `renderBuffer` in Main.cpp) directly into the
 * shared grayscale buffer (blocking lockstep).
 */
SfbStatus sfb_write_argb_frame(SharedFrameBuffer* sfb, const uint32_t* argb_pixels, uint64_t* out_frame_id);

/**
 * Non-blocking variant of sfb_write_argb_frame().
 * Returns SFB_ERR_WOULD_BLOCK immediately if the consumer has not released the slot.
 */
SfbStatus sfb_try_write_argb_frame(SharedFrameBuffer* sfb, const uint32_t* argb_pixels, uint64_t* out_frame_id);

/**
 * Read a 256x240 grayscale frame from shared memory (blocking lockstep).
 * Waits on `sem_ready`, copies pixels and `frame_id`, posts `sem_free`.
 *
 * @param sfb          Initialized handle.
 * @param gray_out     Destination buffer of at least SFB_FRAME_SIZE bytes.
 * @param out_frame_id Optional pointer receiving the read frame_id.
 */
SfbStatus sfb_read_frame(SharedFrameBuffer* sfb, uint8_t* gray_out, uint64_t* out_frame_id);

/**
 * Non-blocking variant of sfb_read_frame().
 * Returns SFB_ERR_WOULD_BLOCK immediately if no new frame is available.
 */
SfbStatus sfb_try_read_frame(SharedFrameBuffer* sfb, uint8_t* gray_out, uint64_t* out_frame_id);

/**
 * Timed variant of sfb_read_frame().
 * Waits up to `timeout_ms` milliseconds; returns SFB_ERR_TIMEOUT on expiry.
 */
SfbStatus sfb_read_frame_timeout(SharedFrameBuffer* sfb, uint8_t* gray_out, uint32_t timeout_ms, uint64_t* out_frame_id);

#ifdef __cplusplus
}
#endif

#endif /* SHARED_FRAME_BUFFER_H */
