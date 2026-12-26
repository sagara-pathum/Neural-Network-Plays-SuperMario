"""Low-level POSIX shared memory reader for the SMBC framebuffer segment.

Matches the exact binary layout defined in ``source/Util/SharedFrameBuffer.h``:

- Default shared memory name: ``/smbc_framebuffer``
- Binary layout (little-endian, zero padding, 61,472 bytes total):
    * Offset  0..31    : ``SfbHeader`` (``<IIIIIIQ``, 32 bytes)
    * Offset 32..61471 : ``uint8[61440]`` grayscale pixels (row-major ``240 x 256``)

Uses ``shm_open`` via ``ctypes`` and ``mmap.mmap`` directly instead of
``multiprocessing.shared_memory`` so Python's ``resource_tracker`` never
attempts to unlink the segment owned by the C++ game process.
"""

from __future__ import annotations

import ctypes
import errno
import mmap
import os
import struct
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Protocol constants matching source/Util/SharedFrameBuffer.h verbatim.
SFB_WIDTH = 256
SFB_HEIGHT = 240
SFB_PIXEL_COUNT = SFB_WIDTH * SFB_HEIGHT                # 61,440 pixels
SFB_BYTES_PER_PIXEL = 1                                 # 8-bit grayscale
SFB_FRAME_SIZE = SFB_PIXEL_COUNT * SFB_BYTES_PER_PIXEL  # 61,440 bytes

SFB_MAGIC = 0x53464231                                  # ASCII "SFB1"
SFB_VERSION = 1

SFB_HEADER_FORMAT = "<IIIIIIQ"
SFB_HEADER_SIZE = struct.calcsize(SFB_HEADER_FORMAT)    # 32 bytes
SFB_TOTAL_SIZE = SFB_HEADER_SIZE + SFB_FRAME_SIZE       # 61,472 bytes

SFB_DEFAULT_SHM_NAME = "/smbc_framebuffer"
SFB_DEFAULT_SEM_FREE_NAME = "/smbc_fb_free"
SFB_DEFAULT_SEM_READY_NAME = "/smbc_fb_ready"
SFB_NAME_MAX = 128

if SFB_HEADER_SIZE != 32:
    raise RuntimeError(f"Unexpected SfbHeader size: {SFB_HEADER_SIZE} (expected 32)")
if SFB_TOTAL_SIZE != 61472:
    raise RuntimeError(f"Unexpected SfbLayout size: {SFB_TOTAL_SIZE} (expected 61472)")


class SharedMemoryError(RuntimeError):
    """Raised when opening, validating, mapping, or reading shared framebuffer memory fails."""


@dataclass(frozen=True)
class SfbHeader:
    """Fixed 32-byte metadata header placed at offset 0 of the framebuffer segment."""

    magic: int
    version: int
    width: int
    height: int
    bytes_per_pixel: int
    frame_size: int
    frame_id: int

    @classmethod
    def from_buffer(cls, buf: bytes | bytearray | memoryview | mmap.mmap) -> "SfbHeader":
        """
        Unpack an ``SfbHeader`` from the start of a raw memory buffer.

        Uses ``struct.unpack_from("<IIIIIIQ", buf, 0)`` because ``SfbHeader`` is
        naturally aligned with zero padding on 32-bit and 64-bit Linux.

        Args:
            buf (bytes | bytearray | memoryview | mmap.mmap): Buffer containing
                at least ``SFB_HEADER_SIZE`` (32) bytes of shared memory data.

        Returns:
            SfbHeader: Parsed header structure containing magic, version,
            dimensions, payload size, and monotonic ``frame_id``.

        Raises:
            struct.error: If ``buf`` contains fewer than 32 bytes.

        Side Effects:
            None.

        Used By:
            ``SharedFrameBufferMemory.open()``, ``read_header()``, and
            ``read_frame_copy()``:
            Validates segment compatibility on attach and reads the current
            ``frame_id`` alongside each frame snapshot.
        """
        fields = struct.unpack_from(SFB_HEADER_FORMAT, buf, 0)
        return cls(*fields)

    def validate(self) -> None:
        """
        Verify that all static header fields match ``SharedFrameBuffer.h``.

        Args:
            None.

        Returns:
            None.

        Raises:
            SharedMemoryError: If magic, version, width, height, bytes per
                pixel, or frame size do not match the expected protocol.

        Side Effects:
            None.

        Used By:
            ``SharedFrameBufferMemory.open()``:
            Prevents misinterpreting stale or incompatible shared memory layouts
            as 256x240 grayscale frames.
        """
        if (
            self.magic != SFB_MAGIC
            or self.version != SFB_VERSION
            or self.width != SFB_WIDTH
            or self.height != SFB_HEIGHT
            or self.bytes_per_pixel != SFB_BYTES_PER_PIXEL
            or self.frame_size != SFB_FRAME_SIZE
        ):
            raise SharedMemoryError(
                "Shared memory header mismatch: "
                f"magic=0x{self.magic:08x} (expected 0x{SFB_MAGIC:08x}), "
                f"version={self.version} (expected {SFB_VERSION}), "
                f"size={self.width}x{self.height}x{self.bytes_per_pixel} "
                f"(expected {SFB_WIDTH}x{SFB_HEIGHT}x{SFB_BYTES_PER_PIXEL}), "
                f"frame_size={self.frame_size} (expected {SFB_FRAME_SIZE})"
            )


def _load_shm_open():
    """
    Resolve the POSIX ``shm_open`` function via ``ctypes``.

    On glibc 2.34+, ``shm_open`` is exported directly by ``libc``. Older
    systems export it from ``librt.so.1``.

    Args:
        None.

    Returns:
        Any: ``ctypes`` callable bound to ``shm_open`` with ``use_errno=True``.

    Raises:
        SharedMemoryError: If ``shm_open`` cannot be located in either library.

    Side Effects:
        Loads ``librt.so.1`` if fallback resolution is required.

    Used By:
        ``SharedFrameBufferMemory.__init__()``:
        Allows opening POSIX shared memory segments directly without external
        C extensions or Python's auto-unlinking resource tracker.
    """
    last_err: Optional[Exception] = None
    for lib_name in (None, "librt.so.1"):
        try:
            lib = ctypes.CDLL(lib_name, use_errno=True)
            func = lib.shm_open
            func.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
            func.restype = ctypes.c_int
            return func
        except (OSError, AttributeError) as exc:
            last_err = exc
    raise SharedMemoryError(f"Could not locate POSIX symbol 'shm_open': {last_err}")


def validate_ipc_name(name: str) -> bytes:
    """
    Validate and UTF-8 encode a POSIX shared memory name.

    POSIX requires shared memory object names to begin with ``'/'``, contain
    no additional slashes, and fit within the implementation buffer limit.

    Args:
        name (str): Shared memory name such as ``"/smbc_framebuffer"``.

    Returns:
        bytes: Validated UTF-8 encoded name suitable for ``shm_open``.

    Raises:
        ValueError: If ``name`` violates POSIX naming rules or exceeds
            ``SFB_NAME_MAX``.

    Side Effects:
        None.

    Used By:
        ``SharedFrameBufferMemory.__init__()``:
        Catches malformed segment names before calling ``shm_open``.
    """
    encoded = name.encode("utf-8")
    if (
        not name.startswith("/")
        or len(name) < 2
        or "/" in name[1:]
        or len(encoded) >= SFB_NAME_MAX
    ):
        raise ValueError(
            f"Invalid POSIX shared memory name {name!r}: must start with '/', "
            f"contain no other '/', and be shorter than {SFB_NAME_MAX} bytes."
        )
    return encoded


class SharedFrameBufferMemory:
    """Read-only mapping to the C++ game engine's POSIX shared framebuffer.

    This class handles only file-descriptor opening, header validation, memory
    mapping, and copying bytes out of the mapped page. Synchronization is kept
    separate in ``PosixSemaphore`` and coordinated by ``Renderer``.
    """

    def __init__(self, shm_name: str = SFB_DEFAULT_SHM_NAME) -> None:
        """
        Prepare a read-only shared framebuffer mapping handle.

        Args:
            shm_name (str): POSIX shared memory object name created by the C++
                game process (default ``"/smbc_framebuffer"``).

        Returns:
            None.

        Raises:
            ValueError: If ``shm_name`` is not a valid POSIX IPC name.
            SharedMemoryError: If ``shm_open`` cannot be resolved.

        Side Effects:
            Resolves the ``shm_open`` C symbol.

        Used By:
            ``Renderer.__init__()``:
            Provides low-level read access to the emulator's grayscale frame
            buffer without leaking ``mmap`` or ``ctypes`` details upward.
        """
        self.shm_name = shm_name
        self._shm_name_b = validate_ipc_name(shm_name)
        self._shm_open = _load_shm_open()
        self._fd: int = -1
        self._mm: Optional[mmap.mmap] = None

    @property
    def is_open(self) -> bool:
        """
        Report whether the shared memory segment is currently mapped.

        Args:
            None.

        Returns:
            bool: ``True`` if the mapping is active; ``False`` otherwise.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``Renderer.is_connected`` and ``Renderer.read_frame()``:
            Determines whether attaching/reconnecting is necessary before read.
        """
        return self._mm is not None

    def open(self) -> SfbHeader:
        """
        Open the shared framebuffer read-only, map it, and validate its header.

        Opens with ``O_RDONLY`` and ``PROT_READ`` so the Python consumer cannot
        accidentally corrupt memory owned by the C++ emulator. Checks
        ``fstat().st_size >= SFB_TOTAL_SIZE`` before mapping to avoid ``SIGBUS``.

        Args:
            None.

        Returns:
            SfbHeader: The validated header read immediately after mapping.

        Raises:
            FileNotFoundError: If the shared memory segment does not exist yet.
            SharedMemoryError: If size validation, ``mmap``, or header
                validation fails.

        Side Effects:
            Opens a file descriptor and creates a shared read-only virtual
            memory mapping in the current process. Rolls back on failure.

        Used By:
            ``Renderer.connect()``:
            Attaches to the game engine's framebuffer segment before opening
            the accompanying semaphores.
        """
        if self._mm is not None:
            return self.read_header()

        try:
            fd = self._shm_open(self._shm_name_b, os.O_RDONLY, 0)
            if fd == -1:
                err = ctypes.get_errno()
                if err == errno.ENOENT:
                    raise FileNotFoundError(err, os.strerror(err), self.shm_name)
                raise SharedMemoryError(f"shm_open({self.shm_name!r}) failed: {os.strerror(err)}")
            self._fd = fd

            st = os.fstat(self._fd)
            if st.st_size < SFB_TOTAL_SIZE:
                raise SharedMemoryError(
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
            return header
        except Exception:
            self.close()
            raise

    def read_header(self) -> SfbHeader:
        """
        Read the current ``SfbHeader`` from the mapped region without locking.

        Args:
            None.

        Returns:
            SfbHeader: Current header fields at offset 0 of shared memory.

        Raises:
            SharedMemoryError: If the shared memory segment is not mapped.

        Side Effects:
            None.

        Used By:
            ``SharedFrameBufferMemory.open()`` and diagnostic callers:
            Inspects current frame metadata such as ``frame_id``.
        """
        if self._mm is None:
            raise SharedMemoryError(f"Shared memory {self.shm_name!r} is not open.")
        return SfbHeader.from_buffer(self._mm)

    def read_frame_copy(self) -> tuple[np.ndarray, int]:
        """
        Copy the current 240x256 grayscale frame and ``frame_id`` out of shm.

        Callers **must** hold the ``/smbc_fb_ready`` semaphore before calling
        this method and post ``/smbc_fb_free`` afterward. Making an explicit
        ``.copy()`` guarantees the returned NumPy array stays immutable once the
        C++ producer is released to overwrite the shared buffer.

        Args:
            None.

        Returns:
            tuple[np.ndarray, int]: ``(frame, frame_id)`` where ``frame`` is a
            fresh contiguous ``(240, 256)`` ``np.uint8`` array.

        Raises:
            SharedMemoryError: If the shared memory segment is not mapped.

        Side Effects:
            Allocates and fills a 61,440-byte NumPy array in process memory.

        Used By:
            ``Renderer.read_frame()``:
            Captures a tear-free frame snapshot inside the semaphore critical
            section before handing it to both the neural network and display.
        """
        if self._mm is None:
            raise SharedMemoryError(f"Shared memory {self.shm_name!r} is not open.")

        header = SfbHeader.from_buffer(self._mm)
        frame = (
            np.frombuffer(
                self._mm,
                dtype=np.uint8,
                count=SFB_FRAME_SIZE,
                offset=SFB_HEADER_SIZE,
            )
            .reshape((SFB_HEIGHT, SFB_WIDTH))
            .copy()
        )
        return frame, header.frame_id

    def close(self) -> None:
        """
        Unmap the local shared memory view and close its file descriptor.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Releases the process-local ``mmap`` region and file descriptor.
            Does **not** call ``shm_unlink()`` so the C++ game retains ownership.

        Used By:
            ``Renderer.close()`` and error-rollback paths in ``open()``:
            Prevents descriptor and mapping leaks on shutdown or failed attach.
        """
        if self._mm is not None:
            self._mm.close()
            self._mm = None

        if self._fd >= 0:
            try:
                os.close(self._fd)
            finally:
                self._fd = -1
