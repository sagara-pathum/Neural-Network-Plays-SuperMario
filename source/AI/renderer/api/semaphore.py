"""POSIX named semaphore bindings for synchronizing shared memory reads.

Uses ``ctypes`` directly against ``libc`` (with fallbacks to ``libpthread.so.0``
and ``librt.so.1`` for older glibc releases) so no compiled third-party IPC
package (such as ``posix_ipc``) is required.

Consumer handles opened by this module never call ``sem_unlink()`` because the
C++ game process creates and owns the named semaphores.
"""

from __future__ import annotations

import ctypes
import errno
import os
import time
from typing import Optional, Tuple

_SEM_FAILED = ctypes.c_void_p(-1).value
_DEFAULT_NAME_MAX = 128


class SemaphoreError(RuntimeError):
    """Raised when opening, waiting on, posting, or closing a POSIX semaphore fails."""


class _Timespec(ctypes.Structure):
    """C ``struct timespec`` layout used by ``sem_timedwait`` on Linux."""

    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


def _load_posix_symbol(name: str, fallback_libs: Tuple[str, ...]):
    """
    Resolve a POSIX C library symbol from the current process or fallback libs.

    On glibc 2.34+, pthread and RT semaphore functions live inside ``libc``.
    Older Linux distributions keep them in ``libpthread.so.0`` or ``librt.so.1``.

    Args:
        name (str): Exact C symbol name to load (for example ``"sem_open"``).
        fallback_libs (Tuple[str, ...]): Shared library names to probe after
            ``libc`` if the symbol is not present in the default namespace.

    Returns:
        Any: A ``ctypes`` callable bound to the resolved C symbol with
        ``use_errno=True`` enabled so callers can inspect ``ctypes.get_errno()``.

    Raises:
        SemaphoreError: If the symbol cannot be loaded from any candidate library.

    Side Effects:
        Loads the target shared library into the current process if not already
        loaded.

    Used By:
        ``_SemaphoreBindings.__init__()``:
        Binds ``sem_open``, ``sem_trywait``, ``sem_timedwait``, ``sem_post``, and
        ``sem_close`` once per semaphore instance without hard-coding a single
        glibc version.
    """
    candidates = (None,) + fallback_libs
    last_err: Optional[Exception] = None
    for lib_name in candidates:
        try:
            lib = ctypes.CDLL(lib_name, use_errno=True)
            return getattr(lib, name)
        except (OSError, AttributeError) as exc:
            last_err = exc
    raise SemaphoreError(f"Could not locate POSIX symbol '{name}': {last_err}")


class _SemaphoreBindings:
    """Typed ``ctypes`` function table for POSIX named semaphore calls."""

    def __init__(self) -> None:
        """
        Bind the POSIX named semaphore C functions required by consumers.

        Args:
            None.

        Returns:
            None.

        Raises:
            SemaphoreError: If any required semaphore symbol cannot be resolved.

        Side Effects:
            Resolves dynamic symbols from ``libc`` / ``libpthread`` / ``librt``.

        Used By:
            ``PosixSemaphore.__init__()``:
            Provides type-checked access to POSIX semaphore syscalls so the
            consumer can synchronize safely with the C++ emulator.
        """
        fallbacks = ("libpthread.so.0", "librt.so.1")

        self.sem_open = _load_posix_symbol("sem_open", fallbacks)
        self.sem_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.sem_open.restype = ctypes.c_void_p

        self.sem_trywait = _load_posix_symbol("sem_trywait", fallbacks)
        self.sem_trywait.argtypes = [ctypes.c_void_p]
        self.sem_trywait.restype = ctypes.c_int

        self.sem_timedwait = _load_posix_symbol("sem_timedwait", fallbacks)
        self.sem_timedwait.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Timespec)]
        self.sem_timedwait.restype = ctypes.c_int

        self.sem_post = _load_posix_symbol("sem_post", fallbacks)
        self.sem_post.argtypes = [ctypes.c_void_p]
        self.sem_post.restype = ctypes.c_int

        self.sem_close = _load_posix_symbol("sem_close", fallbacks)
        self.sem_close.argtypes = [ctypes.c_void_p]
        self.sem_close.restype = ctypes.c_int


def _validate_semaphore_name(name: str, max_len: int = _DEFAULT_NAME_MAX) -> bytes:
    """
    Validate and encode a POSIX named semaphore identifier.

    POSIX requires named IPC objects to start with a single leading ``'/'``
    and contain no additional slashes. Validating early produces clear errors
    before invoking ``sem_open``.

    Args:
        name (str): POSIX semaphore name such as ``"/smbc_fb_ready"``.
        max_len (int): Maximum allowed UTF-8 byte length including the NUL byte.

    Returns:
        bytes: UTF-8 encoded semaphore name safe to pass to ``sem_open``.

    Raises:
        ValueError: If ``name`` violates POSIX naming rules or exceeds ``max_len``.

    Side Effects:
        None.

    Used By:
        ``PosixSemaphore.__init__()``:
        Prevents invalid names from failing opaquely inside C library calls.
    """
    encoded = name.encode("utf-8")
    if (
        not name.startswith("/")
        or len(name) < 2
        or "/" in name[1:]
        or len(encoded) >= max_len
    ):
        raise ValueError(
            f"Invalid POSIX semaphore name {name!r}: must start with '/', contain "
            f"no other '/', and be shorter than {max_len} bytes."
        )
    return encoded


class PosixSemaphore:
    """Wrapper around an existing POSIX named semaphore (consumer handle).

    Only opens existing semaphores (``oflag=0``) and closes the local handle on
    ``close()``. Never calls ``sem_unlink()`` so the owning C++ game process
    retains full lifecycle control.
    """

    def __init__(self, name: str) -> None:
        """
        Prepare a named POSIX semaphore handle without opening it yet.

        Args:
            name (str): Existing semaphore name (e.g. ``"/smbc_fb_ready"``).

        Returns:
            None.

        Raises:
            ValueError: If ``name`` is not a valid POSIX semaphore identifier.
            SemaphoreError: If POSIX semaphore symbols cannot be loaded.

        Side Effects:
            Loads C library bindings via ``_SemaphoreBindings``.

        Used By:
            ``Renderer`` (and standalone framebuffer readers):
            Creates handles for ``/smbc_fb_free`` and ``/smbc_fb_ready`` to run
            the single-producer, single-consumer (SPSC) handshake.
        """
        self.name = name
        self._name_b = _validate_semaphore_name(name)
        self._lib = _SemaphoreBindings()
        self._handle: Optional[int] = None

    @property
    def is_open(self) -> bool:
        """
        Report whether this semaphore handle is currently open.

        Args:
            None.

        Returns:
            bool: ``True`` if ``open()`` succeeded and ``close()`` has not been
            called yet; ``False`` otherwise.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``Renderer`` and ``PosixSemaphore.open()``:
            Guards against duplicate opens and operations on closed handles.
        """
        return self._handle is not None

    def open(self) -> None:
        """
        Open an already-created POSIX named semaphore with ``oflag=0``.

        Args:
            None.

        Returns:
            None.

        Raises:
            FileNotFoundError: If the semaphore does not exist yet (for example,
                the C++ game process has not initialized IPC).
            SemaphoreError: If ``sem_open`` fails for any other reason.

        Side Effects:
            Acquires a kernel semaphore handle in the current process.

        Used By:
            ``Renderer.connect()``:
            Attaches to the game's ``/smbc_fb_free`` and ``/smbc_fb_ready``
            semaphores after the shared framebuffer segment is mapped.
        """
        if self._handle is not None:
            return

        handle = self._lib.sem_open(self._name_b, 0)
        if not handle or handle == _SEM_FAILED:
            err = ctypes.get_errno()
            if err == errno.ENOENT:
                raise FileNotFoundError(err, os.strerror(err), self.name)
            raise SemaphoreError(f"sem_open({self.name!r}) failed: {os.strerror(err)}")
        self._handle = handle

    def wait(self, timeout_ms: Optional[int] = None) -> bool:
        """
        Acquire (decrement) the semaphore, with optional non-blocking or timeout mode.

        Uses ``CLOCK_REALTIME`` deadlines for ``sem_timedwait`` because POSIX
        specifies absolute real-time timestamps. Indefinite waits (``None``)
        still poll in 100 ms chunks so Python signal handlers such as
        ``KeyboardInterrupt`` remain responsive. Retries transparently on
        ``EINTR``.

        Args:
            timeout_ms (Optional[int]): ``0`` (or negative) for non-blocking
                ``sem_trywait``, positive integer for maximum wait time in
                milliseconds, or ``None`` to wait indefinitely.

        Returns:
            bool: ``True`` if the semaphore was acquired; ``False`` if the wait
            timed out or would have blocked in non-blocking mode.

        Raises:
            SemaphoreError: If the handle is closed or the semaphore syscall
                fails with an unexpected error.

        Side Effects:
            Decrements the kernel semaphore count by 1 when returning ``True``.

        Used By:
            ``Renderer.read_frame()``:
            Waits on ``/smbc_fb_ready`` with a short timeout so the window event
            loop stays responsive while waiting for the next game frame.
        """
        if self._handle is None:
            raise SemaphoreError(f"Semaphore {self.name!r} is not open.")

        sem_ptr = ctypes.c_void_p(self._handle)

        if timeout_ms is not None and timeout_ms <= 0:
            while self._lib.sem_trywait(sem_ptr) == -1:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                if err == errno.EAGAIN:
                    return False
                raise SemaphoreError(f"sem_trywait({self.name!r}) failed: {os.strerror(err)}")
            return True

        deadline: Optional[_Timespec] = None
        if timeout_ms is not None:
            now_ns = time.clock_gettime_ns(time.CLOCK_REALTIME)
            deadline_ns = now_ns + timeout_ms * 1_000_000
            sec, nsec = divmod(deadline_ns, 1_000_000_000)
            deadline = _Timespec(tv_sec=sec, tv_nsec=nsec)

        while True:
            if deadline is not None:
                rc = self._lib.sem_timedwait(sem_ptr, ctypes.byref(deadline))
            else:
                chunk_ns = time.clock_gettime_ns(time.CLOCK_REALTIME) + 100_000_000
                sec, nsec = divmod(chunk_ns, 1_000_000_000)
                chunk_ts = _Timespec(tv_sec=sec, tv_nsec=nsec)
                rc = self._lib.sem_timedwait(sem_ptr, ctypes.byref(chunk_ts))

            if rc == 0:
                return True

            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            if err == errno.ETIMEDOUT:
                if deadline is not None:
                    return False
                continue
            raise SemaphoreError(f"sem_timedwait({self.name!r}) failed: {os.strerror(err)}")

    def post(self) -> None:
        """
        Release (increment) the semaphore.

        Args:
            None.

        Returns:
            None.

        Raises:
            SemaphoreError: If the handle is closed or ``sem_post`` fails.

        Side Effects:
            Increments the kernel semaphore count by 1, unblocking the C++ game
            producer if it is waiting on ``/smbc_fb_free``.

        Used By:
            ``Renderer.read_frame()``:
            Signals ``/smbc_fb_free`` immediately after copying the frame bytes
            out of shared memory so the producer can write the next frame.
        """
        if self._handle is None:
            raise SemaphoreError(f"Semaphore {self.name!r} is not open.")

        if self._lib.sem_post(ctypes.c_void_p(self._handle)) == -1:
            err = ctypes.get_errno()
            raise SemaphoreError(f"sem_post({self.name!r}) failed: {os.strerror(err)}")

    def close(self) -> None:
        """
        Close the local semaphore descriptor without unlinking the global name.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Releases the process-local handle obtained from ``sem_open``. Does
            not call ``sem_unlink()`` so the C++ game retains ownership.

        Used By:
            ``Renderer.close()`` and error-rollback paths in ``Renderer.connect()``:
            Ensures no semaphore handles leak across reconnects or shutdown.
        """
        if self._handle is not None:
            self._lib.sem_close(ctypes.c_void_p(self._handle))
            self._handle = None
