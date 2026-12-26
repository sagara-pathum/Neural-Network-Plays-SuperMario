"""Low-level POSIX shared memory and semaphore writer for SMBC controls.

Matches the exact binary layout and SPSC semaphore handshake defined in
``source/Util/SharedControls.h`` / ``SharedControls.c``:

- Shared memory name (default): ``/smbc_controls``
- Named semaphores (default):   ``/smbc_ctrl_free`` (init 1), ``/smbc_ctrl_ready`` (init 0)
- Binary layout (little-endian, zero padding, 32 bytes total):
    * Offset  0..23 : ``ScHeader`` (``<IIIIQ``, 24 bytes)
    * Offset 24..31 : ``ScButtonState`` (``<8B``, 8 bytes indexed by ``ControllerButton``)
    * Combined      : ``<IIIIQ8B``

This module is intentionally self-contained (no imports from ``renderer/`` and
no ``numpy`` / ``pygame`` dependency) so the controller package remains fully
independent. It never calls ``shm_unlink()`` or ``sem_unlink()`` because the
C++ game process creates and owns the IPC objects.
"""

from __future__ import annotations

import ctypes
import errno
import mmap
import os
import struct
import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

# Protocol constants matching source/Util/SharedControls.h verbatim.
SC_BUTTON_COUNT = 8
SC_STATE_SIZE = SC_BUTTON_COUNT                         # 8 bytes (one uint8 per button)

SC_MAGIC = 0x53435431                                   # ASCII "SCT1"
SC_VERSION = 1

SC_HEADER_FORMAT = "<IIIIQ"
SC_HEADER_SIZE = struct.calcsize(SC_HEADER_FORMAT)      # 24 bytes
SC_LAYOUT_FORMAT = "<IIIIQ8B"
SC_TOTAL_SIZE = struct.calcsize(SC_LAYOUT_FORMAT)       # 32 bytes

SC_DEFAULT_SHM_NAME = "/smbc_controls"
SC_DEFAULT_SEM_FREE_NAME = "/smbc_ctrl_free"
SC_DEFAULT_SEM_READY_NAME = "/smbc_ctrl_ready"
SC_NAME_MAX = 128

if SC_HEADER_SIZE != 24:
    raise RuntimeError(f"Unexpected ScHeader size: {SC_HEADER_SIZE} (expected 24)")
if SC_TOTAL_SIZE != 32:
    raise RuntimeError(f"Unexpected ScLayout size: {SC_TOTAL_SIZE} (expected 32)")

_SEM_FAILED = ctypes.c_void_p(-1).value


class SharedControlsError(RuntimeError):
    """Raised when opening, validating, writing, or synchronizing shared controls fails."""


@dataclass(frozen=True)
class ScHeader:
    """Fixed 24-byte metadata header at offset 0 of the shared controls segment."""

    magic: int
    version: int
    button_count: int
    state_size: int
    seq: int

    @classmethod
    def from_buffer(cls, buf: bytes | bytearray | memoryview | mmap.mmap) -> "ScHeader":
        """
        Unpack an ``ScHeader`` from the start of a shared controls buffer.

        Args:
            buf (bytes | bytearray | memoryview | mmap.mmap): Buffer containing
                at least ``SC_HEADER_SIZE`` (24) bytes.

        Returns:
            ScHeader: Parsed header fields including the monotonic ``seq`` counter.

        Raises:
            struct.error: If ``buf`` contains fewer than 24 bytes.

        Side Effects:
            None.

        Used By:
            ``SharedControlsMemory.open()``, ``read_header()``, and ``write_state()``:
            Validates segment layout on attach and reads the current sequence
            number before incrementing it on each write.
        """
        return cls(*struct.unpack_from(SC_HEADER_FORMAT, buf, 0))

    def validate(self) -> None:
        """
        Verify that all static header fields match ``SharedControls.h``.

        Args:
            None.

        Returns:
            None.

        Raises:
            SharedControlsError: If magic, version, button count, or state size
                do not match the expected C protocol.

        Side Effects:
            None.

        Used By:
            ``SharedControlsMemory.open()``:
            Prevents writing controller states into an incompatible shared segment.
        """
        if (
            self.magic != SC_MAGIC
            or self.version != SC_VERSION
            or self.button_count != SC_BUTTON_COUNT
            or self.state_size != SC_STATE_SIZE
        ):
            raise SharedControlsError(
                "Shared controls header mismatch: "
                f"magic=0x{self.magic:08x} (expected 0x{SC_MAGIC:08x}), "
                f"version={self.version} (expected {SC_VERSION}), "
                f"button_count={self.button_count} (expected {SC_BUTTON_COUNT}), "
                f"state_size={self.state_size} (expected {SC_STATE_SIZE})"
            )


class _Timespec(ctypes.Structure):
    """C ``struct timespec`` layout used by ``sem_timedwait`` on Linux."""

    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


def _load_posix_symbol(name: str, fallback_libs: Tuple[str, ...]):
    """
    Resolve a POSIX IPC symbol from ``libc`` with fallback libraries.

    On glibc 2.34+, ``shm_open`` and ``sem_*`` are built into ``libc``. Older
    Linux distributions export them from ``libpthread.so.0`` or ``librt.so.1``.

    Args:
        name (str): Exact C symbol name to resolve.
        fallback_libs (Tuple[str, ...]): Fallback shared library names to try.

    Returns:
        Any: ``ctypes`` callable bound to the requested symbol with
        ``use_errno=True``.

    Raises:
        SharedControlsError: If the symbol cannot be resolved.

    Side Effects:
        Loads fallback shared libraries if needed.

    Used By:
        ``_ControlsIPC.__init__()``:
        Binds all POSIX shared-memory and semaphore syscalls without depending
        on ``renderer/`` or external C extensions.
    """
    last_err: Optional[Exception] = None
    for lib_name in (None,) + fallback_libs:
        try:
            lib = ctypes.CDLL(lib_name, use_errno=True)
            return getattr(lib, name)
        except (OSError, AttributeError) as exc:
            last_err = exc
    raise SharedControlsError(f"Could not locate POSIX symbol '{name}': {last_err}")


class _ControlsIPC:
    """Typed ``ctypes`` bindings for ``shm_open`` and POSIX named semaphores."""

    def __init__(self) -> None:
        """
        Bind the POSIX IPC symbols needed by ``SharedControlsMemory``.

        Args:
            None.

        Returns:
            None.

        Raises:
            SharedControlsError: If any required POSIX symbol cannot be found.

        Side Effects:
            Resolves dynamic symbols from ``libc`` / ``libpthread`` / ``librt``.

        Used By:
            ``SharedControlsMemory.__init__()``:
            Provides low-level shared-memory and semaphore access compatible
            with ``source/Util/SharedControls.c``.
        """
        sem_fallbacks = ("libpthread.so.0", "librt.so.1")

        self.shm_open = _load_posix_symbol("shm_open", ("librt.so.1",))
        self.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
        self.shm_open.restype = ctypes.c_int

        self.sem_open = _load_posix_symbol("sem_open", sem_fallbacks)
        self.sem_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.sem_open.restype = ctypes.c_void_p

        self.sem_trywait = _load_posix_symbol("sem_trywait", sem_fallbacks)
        self.sem_trywait.argtypes = [ctypes.c_void_p]
        self.sem_trywait.restype = ctypes.c_int

        self.sem_timedwait = _load_posix_symbol("sem_timedwait", sem_fallbacks)
        self.sem_timedwait.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Timespec)]
        self.sem_timedwait.restype = ctypes.c_int

        self.sem_post = _load_posix_symbol("sem_post", sem_fallbacks)
        self.sem_post.argtypes = [ctypes.c_void_p]
        self.sem_post.restype = ctypes.c_int

        self.sem_close = _load_posix_symbol("sem_close", sem_fallbacks)
        self.sem_close.argtypes = [ctypes.c_void_p]
        self.sem_close.restype = ctypes.c_int


def validate_ipc_name(name: str) -> bytes:
    """
    Validate and UTF-8 encode a POSIX shared-memory or semaphore name.

    Args:
        name (str): IPC object name such as ``"/smbc_controls"``.

    Returns:
        bytes: UTF-8 encoded name safe for ``shm_open`` / ``sem_open``.

    Raises:
        ValueError: If ``name`` does not start with ``'/'``, contains extra
            slashes, is empty after ``'/'``, or exceeds ``SC_NAME_MAX`` bytes.

    Side Effects:
        None.

    Used By:
        ``SharedControlsMemory.__init__()``:
        Rejects malformed names before issuing C library calls.
    """
    encoded = name.encode("utf-8")
    if (
        not name.startswith("/")
        or len(name) < 2
        or "/" in name[1:]
        or len(encoded) >= SC_NAME_MAX
    ):
        raise ValueError(
            f"Invalid POSIX IPC name {name!r}: must start with '/', contain no "
            f"other '/', and be shorter than {SC_NAME_MAX} bytes."
        )
    return encoded


class SharedControlsMemory:
    """Producer-side POSIX shared memory writer for NES controller inputs.

    Opens the C++ game engine's ``/smbc_controls`` segment read/write and runs
    the exact SPSC semaphore handshake defined in ``SharedControls.c``:
    wait on ``sem_free`` -> write normalized 8-byte button array and increment
    ``seq`` -> post ``sem_ready``. Never unlinks kernel IPC objects.
    """

    def __init__(
        self,
        shm_name: str = SC_DEFAULT_SHM_NAME,
        sem_free_name: str = SC_DEFAULT_SEM_FREE_NAME,
        sem_ready_name: str = SC_DEFAULT_SEM_READY_NAME,
    ) -> None:
        """
        Prepare a shared controls IPC handle without opening it yet.

        Args:
            shm_name (str): POSIX shared memory name (default ``"/smbc_controls"``).
            sem_free_name (str): Free-slot semaphore name (default ``"/smbc_ctrl_free"``).
            sem_ready_name (str): State-ready semaphore name (default ``"/smbc_ctrl_ready"``).

        Returns:
            None.

        Raises:
            ValueError: If any name is invalid or both semaphore names match.
            SharedControlsError: If POSIX IPC symbols cannot be resolved.

        Side Effects:
            Resolves POSIX C library bindings via ``_ControlsIPC``.

        Used By:
            ``Controller.__init__()``:
            Encapsulates all low-level POSIX controller IPC operations.
        """
        if sem_free_name == sem_ready_name:
            raise ValueError("sem_free_name and sem_ready_name must be different.")

        self.shm_name = shm_name
        self.sem_free_name = sem_free_name
        self.sem_ready_name = sem_ready_name

        self._shm_name_b = validate_ipc_name(shm_name)
        self._sem_free_name_b = validate_ipc_name(sem_free_name)
        self._sem_ready_name_b = validate_ipc_name(sem_ready_name)

        self._ipc = _ControlsIPC()
        self._fd: int = -1
        self._mm: Optional[mmap.mmap] = None
        self._sem_free: Optional[int] = None
        self._sem_ready: Optional[int] = None

    @property
    def is_open(self) -> bool:
        """
        Report whether shared memory and both semaphores are currently open.

        Args:
            None.

        Returns:
            bool: ``True`` if attached and ready to write; ``False`` otherwise.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``Controller.is_connected`` and ``SharedControlsMemory.open()``:
            Guards against operations on closed handles and duplicate opens.
        """
        return (
            self._mm is not None
            and self._sem_free is not None
            and self._sem_ready is not None
        )

    def open(self) -> ScHeader:
        """
        Open ``/smbc_controls`` read/write, validate its header, and attach semaphores.

        Verifies ``fstat().st_size >= SC_TOTAL_SIZE`` before mapping to prevent
        ``SIGBUS`` on malformed segments, and rolls back all handles on error.

        Args:
            None.

        Returns:
            ScHeader: Validated 24-byte header read from offset 0.

        Raises:
            FileNotFoundError: If the shared memory object or semaphores do not
                exist yet (game engine has not started).
            SharedControlsError: If size validation, ``mmap``, header validation,
                or ``sem_open`` fails.

        Side Effects:
            Opens a read/write shared mapping and two semaphore handles in the
            current process.

        Used By:
            ``Controller.connect()``:
            Attaches the Python writer to the C++ game engine's controller slot.
        """
        if self.is_open:
            return self.read_header()

        try:
            fd = self._ipc.shm_open(self._shm_name_b, os.O_RDWR, 0)
            if fd == -1:
                err = ctypes.get_errno()
                if err == errno.ENOENT:
                    raise FileNotFoundError(err, os.strerror(err), self.shm_name)
                raise SharedControlsError(
                    f"shm_open({self.shm_name!r}) failed: {os.strerror(err)}"
                )
            self._fd = fd

            st = os.fstat(self._fd)
            if st.st_size < SC_TOTAL_SIZE:
                raise SharedControlsError(
                    f"Shared controls segment {self.shm_name!r} is too small: "
                    f"{st.st_size} bytes (expected at least {SC_TOTAL_SIZE})."
                )

            self._mm = mmap.mmap(
                self._fd,
                SC_TOTAL_SIZE,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )

            header = ScHeader.from_buffer(self._mm)
            header.validate()

            sem_free = self._ipc.sem_open(self._sem_free_name_b, 0)
            if not sem_free or sem_free == _SEM_FAILED:
                err = ctypes.get_errno()
                if err == errno.ENOENT:
                    raise FileNotFoundError(err, os.strerror(err), self.sem_free_name)
                raise SharedControlsError(
                    f"sem_open({self.sem_free_name!r}) failed: {os.strerror(err)}"
                )
            self._sem_free = sem_free

            sem_ready = self._ipc.sem_open(self._sem_ready_name_b, 0)
            if not sem_ready or sem_ready == _SEM_FAILED:
                err = ctypes.get_errno()
                if err == errno.ENOENT:
                    raise FileNotFoundError(err, os.strerror(err), self.sem_ready_name)
                raise SharedControlsError(
                    f"sem_open({self.sem_ready_name!r}) failed: {os.strerror(err)}"
                )
            self._sem_ready = sem_ready

            return header
        except Exception:
            self.close()
            raise

    def read_header(self) -> ScHeader:
        """
        Read the current ``ScHeader`` without waiting on semaphores.

        Args:
            None.

        Returns:
            ScHeader: Current header values stored at offset 0.

        Raises:
            SharedControlsError: If the handle is not open.

        Side Effects:
            None.

        Used By:
            ``SharedControlsMemory.open()`` and diagnostic callers.
        """
        if self._mm is None:
            raise SharedControlsError(f"Shared controls {self.shm_name!r} are not open.")
        return ScHeader.from_buffer(self._mm)

    def _wait_free(self, timeout_ms: Optional[int]) -> bool:
        """
        Wait until the C++ game loop releases the controller input slot.

        Args:
            timeout_ms (Optional[int]): ``0`` (or negative) for non-blocking
                ``sem_trywait``, positive integer for timeout in milliseconds,
                or ``None`` to block (polled in 100 ms chunks for Ctrl+C safety).

        Returns:
            bool: ``True`` if ``sem_free`` was acquired; ``False`` on timeout or
            would-block.

        Raises:
            SharedControlsError: If the semaphore syscall fails unexpectedly.

        Side Effects:
            Decrements ``/smbc_ctrl_free`` when returning ``True``.

        Used By:
            ``SharedControlsMemory.write_state()``:
            Prevents overwriting an input state before the C++ game loop reads it.
        """
        assert self._sem_free is not None
        sem_ptr = ctypes.c_void_p(self._sem_free)

        if timeout_ms is not None and timeout_ms <= 0:
            while self._ipc.sem_trywait(sem_ptr) == -1:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                if err == errno.EAGAIN:
                    return False
                raise SharedControlsError(
                    f"sem_trywait({self.sem_free_name!r}) failed: {os.strerror(err)}"
                )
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
            raise SharedControlsError(
                f"sem_timedwait({self.sem_free_name!r}) failed: {os.strerror(err)}"
            )

    def write_state(
        self,
        button_states: Sequence[int | bool],
        timeout_ms: Optional[int] = 0,
    ) -> Optional[int]:
        """
        Write an 8-button state snapshot into shared memory using SPSC sync.

        Acquires ``sem_free``, normalizes every entry to ``0`` or ``1`` to match
        ``SharedControls.c``, writes bytes ``24..31``, increments ``header.seq``
        at offset ``16..23``, and posts ``sem_ready`` in a ``finally`` block.

        Args:
            button_states (Sequence[int | bool]): Sequence of exactly 8 button
                values ordered according to ``ControllerButton`` (0..7).
            timeout_ms (Optional[int]): ``0`` for non-blocking write (default,
                matching ``sc_try_write_state``), positive integer for timeout
                in ms, or ``None`` to block until the game consumes the prior input.

        Returns:
            Optional[int]: New monotonic ``seq`` number written, or ``None`` if
            the slot was still busy before ``timeout_ms`` elapsed.

        Raises:
            SharedControlsError: If not open or a semaphore syscall fails.
            ValueError: If ``len(button_states) != 8``.

        Side Effects:
            Mutates the shared memory region (``seq`` and ``button_states``)
            and updates both named semaphores.

        Used By:
            ``Controller.update()``:
            Transmits neural network button commands to the running C++ game.
        """
        if not self.is_open or self._mm is None or self._sem_ready is None:
            raise SharedControlsError(f"Shared controls {self.shm_name!r} are not open.")
        if len(button_states) != SC_BUTTON_COUNT:
            raise ValueError(
                f"Expected {SC_BUTTON_COUNT} button states, got {len(button_states)}"
            )

        if not self._wait_free(timeout_ms):
            return None

        normalized = tuple(1 if v else 0 for v in button_states)
        try:
            current_seq = struct.unpack_from("<Q", self._mm, 16)[0]
            next_seq = current_seq + 1
            struct.pack_into("<8B", self._mm, SC_HEADER_SIZE, *normalized)
            struct.pack_into("<Q", self._mm, 16, next_seq)
        finally:
            if self._ipc.sem_post(ctypes.c_void_p(self._sem_ready)) == -1:
                err = ctypes.get_errno()
                raise SharedControlsError(
                    f"sem_post({self.sem_ready_name!r}) failed: {os.strerror(err)}"
                )

        return next_seq

    def close(self) -> None:
        """
        Close local mapping, fd, and semaphore handles without unlinking IPC objects.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Releases process-local ``mmap``, file descriptor, and semaphore
            handles. Never calls ``shm_unlink()`` or ``sem_unlink()``.

        Used By:
            ``Controller.close()`` and error-rollback paths in ``open()``.
        """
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
