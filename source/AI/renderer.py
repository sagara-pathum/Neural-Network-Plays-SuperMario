"""Standalone POSIX shared memory framebuffer reader and live viewer.

Matches the binary layout and SPSC semaphore handshake defined in
``source/Util/SharedFrameBuffer.h`` / ``SharedFrameBuffer.c``:

- Shared memory name (default): ``/smbc_framebuffer``
- Named semaphores (default):   ``/smbc_fb_free`` (init 1), ``/smbc_fb_ready`` (init 0)
- Binary layout (little-endian, zero padding, 61,472 bytes total):
    * Offset  0..31     : ``SfbHeader`` (``<IIIIIIQ``, 32 bytes)
    * Offset 32..61471  : ``uint8[61440]`` grayscale pixels (row-major ``240 x 256``)

This consumer never calls ``shm_unlink`` or ``sem_unlink`` because the C++
game process owns the IPC objects.

Note:
    ``SharedFrameBufferReader`` uses only the Python standard library and
    ``numpy`` (no ``posix_ipc`` build needed, and no ``pygame`` import until
    ``FrameRenderer`` is constructed), so headless ML scripts can reuse it
    directly.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import mmap
import os
import struct
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Protocol constants (must match source/Util/SharedFrameBuffer.h)
# ---------------------------------------------------------------------------

SFB_WIDTH = 256
SFB_HEIGHT = 240
SFB_PIXEL_COUNT = SFB_WIDTH * SFB_HEIGHT          # 61,440 pixels
SFB_BYTES_PER_PIXEL = 1                           # 8-bit grayscale
SFB_FRAME_SIZE = SFB_PIXEL_COUNT * SFB_BYTES_PER_PIXEL  # 61,440 bytes

SFB_MAGIC = 0x53464231                            # "SFB1"
SFB_VERSION = 1

SFB_HEADER_FORMAT = "<IIIIIIQ"
SFB_HEADER_SIZE = struct.calcsize(SFB_HEADER_FORMAT)  # 32 bytes
SFB_TOTAL_SIZE = SFB_HEADER_SIZE + SFB_FRAME_SIZE     # 61,472 bytes

SFB_DEFAULT_SHM_NAME = "/smbc_framebuffer"
SFB_DEFAULT_SEM_FREE_NAME = "/smbc_fb_free"
SFB_DEFAULT_SEM_READY_NAME = "/smbc_fb_ready"
SFB_NAME_MAX = 128

if SFB_HEADER_SIZE != 32:
    raise RuntimeError(f"Unexpected SfbHeader size: {SFB_HEADER_SIZE} (expected 32)")
if SFB_TOTAL_SIZE != 61472:
    raise RuntimeError(f"Unexpected SfbLayout size: {SFB_TOTAL_SIZE} (expected 61472)")


# ---------------------------------------------------------------------------
# Exceptions & Header model
# ---------------------------------------------------------------------------

class SharedFrameBufferError(RuntimeError):
    """Raised when attaching to or reading from the shared framebuffer fails."""


@dataclass(frozen=True)
class SfbHeader:
    """Fixed 32-byte metadata header at offset 0 of the shared memory region."""

    magic: int
    version: int
    width: int
    height: int
    bytes_per_pixel: int
    frame_size: int
    frame_id: int

    @classmethod
    def from_buffer(cls, buf: bytes | bytearray | memoryview) -> "SfbHeader":
        """Unpack an ``SfbHeader`` from the start of ``buf``."""
        fields = struct.unpack_from(SFB_HEADER_FORMAT, buf, 0)
        return cls(*fields)

    def validate(self) -> None:
        """Raise ``SharedFrameBufferError`` if any static field mismatches."""
        if (
            self.magic != SFB_MAGIC
            or self.version != SFB_VERSION
            or self.width != SFB_WIDTH
            or self.height != SFB_HEIGHT
            or self.bytes_per_pixel != SFB_BYTES_PER_PIXEL
            or self.frame_size != SFB_FRAME_SIZE
        ):
            raise SharedFrameBufferError(
                "Shared memory header mismatch: "
                f"magic=0x{self.magic:08x} (expected 0x{SFB_MAGIC:08x}), "
                f"version={self.version} (expected {SFB_VERSION}), "
                f"size={self.width}x{self.height}x{self.bytes_per_pixel} "
                f"(expected {SFB_WIDTH}x{SFB_HEIGHT}x{SFB_BYTES_PER_PIXEL}), "
                f"frame_size={self.frame_size} (expected {SFB_FRAME_SIZE})"
            )


# ---------------------------------------------------------------------------
# POSIX IPC bindings (ctypes -> libc / librt / libpthread)
# ---------------------------------------------------------------------------

class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


_SEM_FAILED = ctypes.c_void_p(-1).value


def _load_posix_symbol(name: str, fallback_libs: Tuple[str, ...]):
    """Load a POSIX C symbol from libc, falling back to librt/libpthread."""
    candidates = (None,) + fallback_libs
    last_err: Optional[Exception] = None
    for lib_name in candidates:
        try:
            lib = ctypes.CDLL(lib_name, use_errno=True)
            return getattr(lib, name)
        except (OSError, AttributeError) as exc:
            last_err = exc
    raise SharedFrameBufferError(f"Could not locate POSIX symbol '{name}': {last_err}")


class _PosixIPC:
    """Thin ctypes wrapper for ``shm_open`` and POSIX named semaphores."""

    def __init__(self) -> None:
        self.shm_open = _load_posix_symbol("shm_open", ("librt.so.1",))
        self.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
        self.shm_open.restype = ctypes.c_int

        self.sem_open = _load_posix_symbol("sem_open", ("libpthread.so.0", "librt.so.1"))
        self.sem_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.sem_open.restype = ctypes.c_void_p

        self.sem_trywait = _load_posix_symbol("sem_trywait", ("libpthread.so.0", "librt.so.1"))
        self.sem_trywait.argtypes = [ctypes.c_void_p]
        self.sem_trywait.restype = ctypes.c_int

        self.sem_timedwait = _load_posix_symbol("sem_timedwait", ("libpthread.so.0", "librt.so.1"))
        self.sem_timedwait.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Timespec)]
        self.sem_timedwait.restype = ctypes.c_int

        self.sem_post = _load_posix_symbol("sem_post", ("libpthread.so.0", "librt.so.1"))
        self.sem_post.argtypes = [ctypes.c_void_p]
        self.sem_post.restype = ctypes.c_int

        self.sem_close = _load_posix_symbol("sem_close", ("libpthread.so.0", "librt.so.1"))
        self.sem_close.argtypes = [ctypes.c_void_p]
        self.sem_close.restype = ctypes.c_int


def _validate_ipc_name(name: str) -> bytes:
    encoded = name.encode("utf-8")
    if (
        not name.startswith("/")
        or len(name) < 2
        or "/" in name[1:]
        or len(encoded) >= SFB_NAME_MAX
    ):
        raise ValueError(
            f"Invalid POSIX IPC name {name!r}: must start with '/', contain no "
            f"other '/', and be shorter than {SFB_NAME_MAX} bytes."
        )
    return encoded


# ---------------------------------------------------------------------------
# Reusable SharedFrameBufferReader
# ---------------------------------------------------------------------------

class SharedFrameBufferReader:
    """Consumer-side reader for the ``SharedFrameBuffer`` POSIX IPC channel.

    Opens the shared memory segment read-only and never unlinks kernel IPC
    objects on ``close()``.
    """

    def __init__(
        self,
        shm_name: str = SFB_DEFAULT_SHM_NAME,
        sem_free_name: str = SFB_DEFAULT_SEM_FREE_NAME,
        sem_ready_name: str = SFB_DEFAULT_SEM_READY_NAME,
    ) -> None:
        if sem_free_name == sem_ready_name:
            raise ValueError("sem_free_name and sem_ready_name must be different.")

        self.shm_name = shm_name
        self.sem_free_name = sem_free_name
        self.sem_ready_name = sem_ready_name

        self._shm_name_b = _validate_ipc_name(shm_name)
        self._sem_free_name_b = _validate_ipc_name(sem_free_name)
        self._sem_ready_name_b = _validate_ipc_name(sem_ready_name)

        self._ipc = _PosixIPC()
        self._fd: int = -1
        self._mm: Optional[mmap.mmap] = None
        self._sem_free: Optional[int] = None
        self._sem_ready: Optional[int] = None

    @property
    def is_open(self) -> bool:
        return (
            self._mm is not None
            and self._sem_free is not None
            and self._sem_ready is not None
        )

    def __enter__(self) -> "SharedFrameBufferReader":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> SfbHeader:
        """Attach to an existing shared framebuffer and validate its header.

        Raises:
            FileNotFoundError: If the shared memory object or semaphores do not
                exist yet (e.g., game process has not started).
            SharedFrameBufferError: If size/header validation or mapping fails.
        """
        if self.is_open:
            return self.read_header()

        try:
            fd = self._ipc.shm_open(self._shm_name_b, os.O_RDONLY, 0)
            if fd == -1:
                err = ctypes.get_errno()
                if err == errno.ENOENT:
                    raise FileNotFoundError(err, os.strerror(err), self.shm_name)
                raise SharedFrameBufferError(f"shm_open({self.shm_name!r}) failed: {os.strerror(err)}")
            self._fd = fd

            st = os.fstat(self._fd)
            if st.st_size < SFB_TOTAL_SIZE:
                raise SharedFrameBufferError(
                    f"Shared memory segment {self.shm_name!r} is too small: "
                    f"{st.st_size} bytes (expected at least {SFB_TOTAL_SIZE})."
                )

            self._mm = mmap.mmap(
                self._fd,
                SFB_TOTAL_SIZE,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ,
            )

            header = SfbHeader.from_buffer(self._mm)
            header.validate()

            sem_free = self._ipc.sem_open(self._sem_free_name_b, 0)
            if not sem_free or sem_free == _SEM_FAILED:
                err = ctypes.get_errno()
                if err == errno.ENOENT:
                    raise FileNotFoundError(err, os.strerror(err), self.sem_free_name)
                raise SharedFrameBufferError(
                    f"sem_open({self.sem_free_name!r}) failed: {os.strerror(err)}"
                )
            self._sem_free = sem_free

            sem_ready = self._ipc.sem_open(self._sem_ready_name_b, 0)
            if not sem_ready or sem_ready == _SEM_FAILED:
                err = ctypes.get_errno()
                if err == errno.ENOENT:
                    raise FileNotFoundError(err, os.strerror(err), self.sem_ready_name)
                raise SharedFrameBufferError(
                    f"sem_open({self.sem_ready_name!r}) failed: {os.strerror(err)}"
                )
            self._sem_ready = sem_ready

            return header
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Close local mapping and semaphore handles without unlinking IPC objects."""
        if self._mm is not None:
            self._mm.close()
            self._mm = None

        if self._fd >= 0:
            try:
                os.close(self._fd)
            finally:
                self._fd = -1

        if self._sem_free is not None:
            self._ipc.sem_close(ctypes.c_void_p(self._sem_free))
            self._sem_free = None

        if self._sem_ready is not None:
            self._ipc.sem_close(ctypes.c_void_p(self._sem_ready))
            self._sem_ready = None

    def read_header(self) -> SfbHeader:
        """Read the current ``SfbHeader`` without waiting on semaphores."""
        if self._mm is None:
            raise SharedFrameBufferError("SharedFrameBufferReader is not open.")
        return SfbHeader.from_buffer(self._mm)

    def _wait_ready(self, timeout_ms: Optional[int]) -> bool:
        """Wait on ``sem_ready``. Returns True if acquired, False on timeout/would-block."""
        assert self._sem_ready is not None
        sem_ptr = ctypes.c_void_p(self._sem_ready)

        if timeout_ms is not None and timeout_ms <= 0:
            while self._ipc.sem_trywait(sem_ptr) == -1:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                if err == errno.EAGAIN:
                    return False
                raise SharedFrameBufferError(f"sem_trywait failed: {os.strerror(err)}")
            return True

        deadline: Optional[_Timespec] = None
        if timeout_ms is not None:
            now_ns = time.clock_gettime_ns(time.CLOCK_REALTIME)
            deadline_ns = now_ns + timeout_ms * 1_000_000
            sec, nsec = divmod(deadline_ns, 1_000_000_000)
            deadline = _Timespec(tv_sec=sec, tv_nsec=nsec)

        while True:
            if deadline is not None:
                rc = self._ipc.sem_timedwait(sem_ptr, ctypes.byref(deadline))
            else:
                # Poll in small chunks so Python signal handlers (e.g. Ctrl+C) stay responsive.
                chunk_ns = time.clock_gettime_ns(time.CLOCK_REALTIME) + 100_000_000
                sec, nsec = divmod(chunk_ns, 1_000_000_000)
                chunk_ts = _Timespec(tv_sec=sec, tv_nsec=nsec)
                rc = self._ipc.sem_timedwait(sem_ptr, ctypes.byref(chunk_ts))

            if rc == 0:
                return True

            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            if err == errno.ETIMEDOUT:
                if deadline is not None:
                    return False
                continue
            raise SharedFrameBufferError(f"sem_timedwait failed: {os.strerror(err)}")

    def read_frame(self, timeout_ms: Optional[int] = 50) -> Optional[Tuple[np.ndarray, int]]:
        """Read the next grayscale frame using the SPSC semaphore handshake.

        Waits on ``sem_ready``, copies the ``(240, 256)`` ``uint8`` pixel array
        and ``frame_id``, and immediately posts ``sem_free``.

        Args:
            timeout_ms: ``0`` for non-blocking, positive integer for timeout in
                milliseconds, or ``None`` to wait indefinitely.

        Returns:
            ``(frame, frame_id)`` where ``frame`` is a contiguous ``(240, 256)``
            ``uint8`` copy, or ``None`` if no new frame arrived before timeout.
        """
        if not self.is_open or self._mm is None or self._sem_free is None:
            raise SharedFrameBufferError("SharedFrameBufferReader is not open.")

        if not self._wait_ready(timeout_ms):
            return None

        try:
            header = SfbHeader.from_buffer(self._mm)
            frame = np.frombuffer(
                self._mm,
                dtype=np.uint8,
                count=SFB_FRAME_SIZE,
                offset=SFB_HEADER_SIZE,
            ).reshape((SFB_HEIGHT, SFB_WIDTH)).copy()
            frame_id = header.frame_id
        finally:
            if self._ipc.sem_post(ctypes.c_void_p(self._sem_free)) == -1:
                err = ctypes.get_errno()
                raise SharedFrameBufferError(f"sem_post(sem_free) failed: {os.strerror(err)}")

        return frame, frame_id


# ---------------------------------------------------------------------------
# Scalable Live Renderer (pygame)
# ---------------------------------------------------------------------------

class FrameRenderer:
    """Real-time nearest-neighbor viewer for ``(240, 256)`` grayscale frames."""

    def __init__(
        self,
        scale: int = 3,
        title: str = "SMBC AI Framebuffer",
        resizable: bool = True,
        target_fps: int = 60,
    ) -> None:
        if scale < 1:
            raise ValueError(f"scale must be >= 1, got {scale}")

        import pygame  # Lazy import so headless ML code doesn't require pygame.

        self._pygame = pygame
        self.scale = scale
        self.base_title = title
        self.resizable = resizable
        self.target_fps = target_fps

        self._window_size: Tuple[int, int] = (SFB_WIDTH * scale, SFB_HEIGHT * scale)
        self._screen: Optional["pygame.Surface"] = None
        self._frame_surface: Optional["pygame.Surface"] = None
        self._clock: Optional["pygame.time.Clock"] = None
        self._last_title_update: float = 0.0
        self._fps_frames: int = 0
        self._fps_window_start: float = 0.0
        self._current_fps: float = 0.0
        self._running: bool = False

    def __enter__(self) -> "FrameRenderer":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        """Initialize pygame and open the display window."""
        pg = self._pygame
        if self._screen is not None:
            return

        pg.init()
        flags = pg.RESIZABLE if self.resizable else 0
        self._screen = pg.display.set_mode(self._window_size, flags)
        self._frame_surface = pg.Surface((SFB_WIDTH, SFB_HEIGHT))
        self._clock = pg.time.Clock()
        self._fps_window_start = time.monotonic()
        self._fps_frames = 0
        self._current_fps = 0.0
        self._running = True
        pg.display.set_caption(f"{self.base_title} | Waiting for stream...")

    def close(self) -> None:
        """Close the pygame window and shut down pygame cleanly."""
        if self._screen is not None:
            self._pygame.quit()
            self._screen = None
            self._frame_surface = None
            self._clock = None
        self._running = False

    def poll_events(self) -> bool:
        """Process window/keyboard events. Returns False when user requests quit."""
        pg = self._pygame
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self._running = False
                return False
            if event.type == pg.KEYDOWN and event.key in (pg.K_ESCAPE, pg.K_q):
                self._running = False
                return False
            if event.type == pg.VIDEORESIZE and self.resizable:
                self._window_size = (max(1, event.w), max(1, event.h))
                self._screen = pg.display.set_mode(self._window_size, pg.RESIZABLE)
        return self._running

    def _update_title(self, text: str, force: bool = False) -> None:
        now = time.monotonic()
        if force or (now - self._last_title_update) >= 0.25:
            self._pygame.display.set_caption(text)
            self._last_title_update = now

    def show_waiting(self, shm_name: str) -> None:
        """Render a blank dark frame and display waiting status in the title."""
        if self._screen is None:
            return
        self._screen.fill((18, 18, 18))
        self._pygame.display.flip()
        self._update_title(f"{self.base_title} | Waiting for {shm_name}...")

    def render(self, frame: np.ndarray, frame_id: int) -> None:
        """Draw a single ``(240, 256)`` ``uint8`` grayscale frame with sharp scaling."""
        if self._screen is None or self._frame_surface is None:
            raise RuntimeError("FrameRenderer is not open.")
        if frame.shape != (SFB_HEIGHT, SFB_WIDTH) or frame.dtype != np.uint8:
            raise ValueError(
                f"Expected frame shape ({SFB_HEIGHT}, {SFB_WIDTH}) and dtype uint8, "
                f"got {frame.shape} and {frame.dtype}"
            )

        pg = self._pygame
        rgb = np.repeat(frame[:, :, None], 3, axis=2)
        src_surface = pg.image.frombuffer(rgb, (SFB_WIDTH, SFB_HEIGHT), "RGB")

        win_w, win_h = self._screen.get_size()
        scale = min(win_w / SFB_WIDTH, win_h / SFB_HEIGHT)
        dst_w = max(1, int(round(SFB_WIDTH * scale)))
        dst_h = max(1, int(round(SFB_HEIGHT * scale)))
        offset_x = (win_w - dst_w) // 2
        offset_y = (win_h - dst_h) // 2

        self._screen.fill((0, 0, 0))
        if (dst_w, dst_h) == (SFB_WIDTH, SFB_HEIGHT):
            self._screen.blit(src_surface, (offset_x, offset_y))
        else:
            # pygame.transform.scale uses nearest-neighbor scaling (crisp pixels).
            scaled = pg.transform.scale(src_surface, (dst_w, dst_h))
            self._screen.blit(scaled, (offset_x, offset_y))
        pg.display.flip()

        # Update rolling FPS estimate.
        self._fps_frames += 1
        now = time.monotonic()
        elapsed = now - self._fps_window_start
        if elapsed >= 0.5:
            self._current_fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_window_start = now

        self._update_title(
            f"{self.base_title} | Frame {frame_id} | {self._current_fps:.1f} FPS"
        )

    def run(self, reader: SharedFrameBufferReader, timeout_ms: int = 50) -> None:
        """Main viewer loop: wait for shared memory, attach, and render frames."""
        self.open()
        try:
            while self.poll_events():
                if not reader.is_open:
                    try:
                        reader.open()
                        self._update_title(f"{self.base_title} | Connected", force=True)
                    except FileNotFoundError:
                        self.show_waiting(reader.shm_name)
                        time.sleep(0.1)
                        continue

                result = reader.read_frame(timeout_ms=timeout_ms)
                if result is not None:
                    frame, frame_id = result
                    self.render(frame, frame_id)
                elif self._clock is not None:
                    self._clock.tick(self.target_fps)
        finally:
            reader.close()
            self.close()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display 256x240 grayscale frames from SMBC POSIX shared memory."
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=3,
        help="Initial integer display scale factor (default: 3 -> 768x720).",
    )
    parser.add_argument(
        "--shm-name",
        default=SFB_DEFAULT_SHM_NAME,
        help=f"POSIX shared memory name (default: {SFB_DEFAULT_SHM_NAME}).",
    )
    parser.add_argument(
        "--sem-free-name",
        default=SFB_DEFAULT_SEM_FREE_NAME,
        help=f"POSIX free-slot semaphore name (default: {SFB_DEFAULT_SEM_FREE_NAME}).",
    )
    parser.add_argument(
        "--sem-ready-name",
        default=SFB_DEFAULT_SEM_READY_NAME,
        help=f"POSIX frame-ready semaphore name (default: {SFB_DEFAULT_SEM_READY_NAME}).",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=50,
        help="Semaphore wait timeout per poll in milliseconds (default: 50).",
    )
    parser.add_argument(
        "--fixed",
        action="store_true",
        help="Disable window resizing.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    reader = SharedFrameBufferReader(
        shm_name=args.shm_name,
        sem_free_name=args.sem_free_name,
        sem_ready_name=args.sem_ready_name,
    )
    renderer = FrameRenderer(
        scale=args.scale,
        resizable=not args.fixed,
    )
    try:
        renderer.run(reader, timeout_ms=args.timeout_ms)
    except KeyboardInterrupt:
        reader.close()
        renderer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
