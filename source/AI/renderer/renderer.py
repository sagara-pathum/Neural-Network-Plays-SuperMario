"""Public facade for the SMBC framebuffer reader and live display renderer.

Coordinates the low-level shared-memory and semaphore APIs together with frame
validation, FPS tracking, and the Pygame display window so callers such as
``AI/main.py`` only need a single clean ``Renderer`` interface.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional, Tuple

import numpy as np

from .api.semaphore import PosixSemaphore
from .api.shared_memory import (
    SFB_DEFAULT_SEM_FREE_NAME,
    SFB_DEFAULT_SEM_READY_NAME,
    SFB_DEFAULT_SHM_NAME,
    SfbHeader,
    SharedFrameBufferMemory,
)
from .module.display import DisplayWindow
from .module.fps import FpsTracker
from .module.frame_processor import validate_frame


class Renderer:
    """High-level interface for reading and displaying SMBC grayscale frames.

    Designed for two usage patterns:

    1. **Integrated AI loop (single SPSC consumer)**: ``main.py`` calls
       ``read_frame()`` once per step, feeds that frame to the neural network,
       and passes the exact same frame to ``render(frame, frame_id=...)``.
    2. **Standalone viewer**: call ``run()`` directly to connect, wait for the
       game, and render frames continuously.
    """

    def __init__(
        self,
        scale: int = 3,
        title: str = "SMBC AI Framebuffer",
        resizable: bool = True,
        target_fps: int = 60,
        shm_name: str = SFB_DEFAULT_SHM_NAME,
        sem_free_name: str = SFB_DEFAULT_SEM_FREE_NAME,
        sem_ready_name: str = SFB_DEFAULT_SEM_READY_NAME,
    ) -> None:
        """
        Configure the renderer and its internal IPC and display components.

        Args:
            scale (int): Initial integer scale factor for the ``256x240`` window
                (default ``3`` -> ``768x720``).
            title (str): Base title shown in the viewer window caption.
            resizable (bool): Whether the user can resize the display window.
            target_fps (int): Idle polling frame-rate cap when no frame arrives.
            shm_name (str): POSIX shared memory name (default ``"/smbc_framebuffer"``).
            sem_free_name (str): Free-slot semaphore name (default ``"/smbc_fb_free"``).
            sem_ready_name (str): Frame-ready semaphore name (default ``"/smbc_fb_ready"``).

        Returns:
            None.

        Raises:
            ValueError: If semaphore names match, any IPC name is invalid, or
                display parameters are out of range.

        Side Effects:
            Loads POSIX symbol bindings via ``api/``. Does **not** open shared
            memory or launch a Pygame window until ``connect()`` / ``start()``.

        Used By:
            ``AI/main.py`` and standalone viewer scripts:
            Single entry point hiding IPC, semaphore, and Pygame details.
        """
        if sem_free_name == sem_ready_name:
            raise ValueError("sem_free_name and sem_ready_name must be different.")

        self.shm_name = shm_name
        self.sem_free_name = sem_free_name
        self.sem_ready_name = sem_ready_name

        self._memory = SharedFrameBufferMemory(shm_name=shm_name)
        self._sem_free = PosixSemaphore(name=sem_free_name)
        self._sem_ready = PosixSemaphore(name=sem_ready_name)
        self._display = DisplayWindow(
            scale=scale,
            title=title,
            resizable=resizable,
            target_fps=target_fps,
        )
        self._fps = FpsTracker(window_seconds=0.5)

    @property
    def is_connected(self) -> bool:
        """
        Report whether the shared framebuffer and both semaphores are attached.

        Args:
            None.

        Returns:
            bool: ``True`` when memory and both SPSC semaphores are open.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``AI/main.py`` and ``Renderer.run()``:
            Checks whether ``connect()`` should be retried while waiting for
            the C++ game process to start.
        """
        return (
            self._memory.is_open
            and self._sem_free.is_open
            and self._sem_ready.is_open
        )

    @property
    def is_running(self) -> bool:
        """
        Report whether the display window is currently open.

        Args:
            None.

        Returns:
            bool: ``True`` if ``start()`` has opened the display window and it
            has not yet been closed.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            Callers checking renderer lifecycle state before rendering.
        """
        return self._display.is_open

    @property
    def fps(self) -> float:
        """
        Return the current rolling rendered FPS estimate.

        Args:
            None.

        Returns:
            float: Rolling frames-per-second measurement from ``FpsTracker``.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``AI/main.py`` or telemetry scripts inspecting render throughput.
        """
        return self._fps.fps

    def __enter__(self) -> "Renderer":
        """
        Enter context manager and open the display window.

        Args:
            None.

        Returns:
            Renderer: This renderer instance with its display window started.

        Raises:
            ImportError: If ``pygame`` is unavailable when opening the window.

        Side Effects:
            Calls ``start()`` to open the Pygame display window.

        Used By:
            ``with Renderer() as renderer:`` blocks for automatic cleanup.
        """
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """
        Exit context manager and release both IPC and display resources.

        Args:
            exc_type (Any): Exception class, if an exception occurred.
            exc (Any): Exception instance, if any.
            tb (Any): Traceback object, if any.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Calls ``close()`` to release mappings, semaphores, and the window.

        Used By:
            ``with Renderer() as renderer:`` blocks.
        """
        self.close()

    def start(self) -> None:
        """
        Open the display window and reset FPS tracking.

        Does not require the C++ game process to be running yet; call
        ``connect()`` (or let ``read_frame()`` reconnect automatically) once
        shared memory is available.

        Args:
            None.

        Returns:
            None.

        Raises:
            ImportError: If ``pygame`` is not installed.

        Side Effects:
            Initializes Pygame, creates the OS window, and resets FPS counters.

        Used By:
            ``AI/main.py`` and ``Renderer.run()``:
            Starts visual rendering at application startup.
        """
        self._display.open()
        self._fps.reset()

    def connect(self) -> SfbHeader:
        """
        Attach to the C++ game engine's shared framebuffer and SPSC semaphores.

        Rolls back all acquired handles if any step fails so callers can safely
        retry in a wait loop without leaking file descriptors.

        Args:
            None.

        Returns:
            SfbHeader: Validated 32-byte header from the attached segment.

        Raises:
            FileNotFoundError: If shared memory or semaphores do not exist yet.
            SharedMemoryError: If segment size or header validation fails.
            SemaphoreError: If opening a semaphore fails unexpectedly.

        Side Effects:
            Maps ``/smbc_framebuffer`` read-only and opens both semaphores.

        Used By:
            ``AI/main.py`` and ``Renderer.run()``:
            Connects once before entering the main loop or retries while waiting.
        """
        if self.is_connected:
            return self._memory.read_header()

        try:
            header = self._memory.open()
            self._sem_free.open()
            self._sem_ready.open()
            self._display.set_title(f"{self._display.base_title} | Connected", force=True)
            return header
        except Exception:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        """
        Close local shared memory and semaphore handles without unlinking them.

        Leaves the display window open so the caller can reconnect or shut down
        the window separately.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Releases process-local ``mmap``, fd, and semaphore handles. Never
            calls ``shm_unlink()`` or ``sem_unlink()``.

        Used By:
            ``Renderer.close()`` and rollback logic inside ``Renderer.connect()``.
        """
        self._sem_ready.close()
        self._sem_free.close()
        self._memory.close()

    def read_frame(self, timeout_ms: Optional[int] = 50) -> Optional[Tuple[np.ndarray, int]]:
        """
        Acquire the next grayscale frame using the SPSC semaphore handshake.

        Performs the complete single-consumer protocol:
          1. Wait on ``/smbc_fb_ready`` (with optional timeout).
          2. Copy the ``(240, 256)`` ``uint8`` pixels and ``frame_id`` out of shm.
          3. Post ``/smbc_fb_free`` inside a ``finally`` block so a copy error
             can never deadlock the C++ game producer.

        Args:
            timeout_ms (Optional[int]): ``0`` for non-blocking, positive integer
                for maximum wait in milliseconds, or ``None`` to block.

        Returns:
            Optional[Tuple[np.ndarray, int]]: ``(frame, frame_id)`` copy if a new
            frame arrived, or ``None`` on timeout / would-block.

        Raises:
            SharedMemoryError: If not connected to shared memory.
            SemaphoreError: If semaphore wait or post fails unexpectedly.

        Side Effects:
            Decrements ``/smbc_fb_ready``, allocates a copied NumPy array, and
            increments ``/smbc_fb_free``.

        Used By:
            ``AI/main.py`` and ``Renderer.run()``:
            Acquires each frame **once** so the neural network and display share
            the exact same snapshot without competing for SPSC tokens.
        """
        if not self.is_connected:
            raise RuntimeError("Renderer is not connected. Call connect() first.")

        if not self._sem_ready.wait(timeout_ms=timeout_ms):
            return None

        try:
            frame, frame_id = self._memory.read_frame_copy()
        finally:
            self._sem_free.post()

        return frame, frame_id

    def process_events(self) -> bool:
        """
        Pump pending window and keyboard events (close button, ``Esc``, ``q``, resize).

        Args:
            None.

        Returns:
            bool: ``True`` to continue running; ``False`` if the user asked to quit.

        Raises:
            None.

        Side Effects:
            Drains Pygame events and updates window dimensions on resize.

        Used By:
            ``AI/main.py`` and ``Renderer.run()``:
            Keeps the window responsive every loop iteration.
        """
        return self._display.poll_events()

    def show_waiting(self) -> None:
        """
        Show an idle dark frame while waiting for the C++ game process to start.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Redraws the display window and updates its title bar.

        Used By:
            ``AI/main.py`` and ``Renderer.run()``:
            Signals waiting status cleanly instead of freezing or crashing.
        """
        self._display.show_waiting(self.shm_name)

    def render(self, frame: np.ndarray, frame_id: int = 0) -> None:
        """
        Validate and display a grayscale frame, updating FPS and window title.

        Works independently of shared memory: any caller with a ``(240, 256)``
        ``uint8`` NumPy array can pass it directly to ``render()``.

        Args:
            frame (np.ndarray): ``(240, 256)`` ``np.uint8`` grayscale image.
            frame_id (int): Optional monotonic frame identifier for the caption.

        Returns:
            None.

        Raises:
            ValueError: If ``frame`` has invalid shape, type, or dtype.
            RuntimeError: If ``start()`` has not been called yet.

        Side Effects:
            Updates the display window, flips the screen buffer, ticks FPS, and
            periodically refreshes the OS window caption.

        Used By:
            ``AI/main.py``, ``Renderer.run()``, and standalone scripts:
            Draws the current observation using crisp nearest-neighbor scaling.
        """
        validate_frame(frame)
        self._display.draw_frame(frame)
        fps = self._fps.tick()
        self._display.set_title(
            f"{self._display.base_title} | Frame {frame_id} | {fps:.1f} FPS"
        )

    def run(self, timeout_ms: int = 50) -> None:
        """
        Run the renderer as a standalone live framebuffer viewer.

        Waits for the C++ game process if it has not started yet, reconnects
        cleanly, renders incoming frames, and shuts down on close / ``Esc`` / ``q``.

        Args:
            timeout_ms (int): Semaphore wait timeout per loop iteration in ms.

        Returns:
            None.

        Raises:
            None (``KeyboardInterrupt`` is handled by CLI entry point).

        Side Effects:
            Opens the window, attaches to shared memory, renders frames in a
            loop, and closes all local resources before returning.

        Used By:
            ``main()`` when running ``renderer.py`` standalone without an AI agent.
        """
        self.start()
        try:
            while self.process_events():
                if not self.is_connected:
                    try:
                        self.connect()
                    except FileNotFoundError:
                        self.show_waiting()
                        time.sleep(0.1)
                        continue

                result = self.read_frame(timeout_ms=timeout_ms)
                if result is not None:
                    frame, frame_id = result
                    self.render(frame, frame_id=frame_id)
                else:
                    self._display.idle_tick()
        finally:
            self.close()

    def close(self) -> None:
        """
        Release shared memory handles, semaphore handles, and the display window.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Closes local IPC descriptors (without unlinking) and shuts down Pygame.

        Used By:
            ``AI/main.py``, ``Renderer.__exit__()``, and ``Renderer.run()``:
            Guarantees clean teardown on exit.
        """
        self.disconnect()
        self._display.close()


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse command-line options for running the standalone framebuffer viewer.

    Args:
        argv (Optional[list[str]]): Argument list, or ``None`` to use ``sys.argv``.

    Returns:
        argparse.Namespace: Parsed viewer configuration options.

    Raises:
        SystemExit: If invalid CLI arguments or ``--help`` are passed.

    Side Effects:
        May print usage text to stdout/stderr.

    Used By:
        ``main()`` in ``renderer.py`` when invoked directly as a viewer module.
    """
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
    """
    Standalone CLI entry point for viewing SMBC frames without the AI loop.

    Args:
        argv (Optional[list[str]]): Optional CLI argument overrides.

    Returns:
        int: Process exit status code (``0`` on clean shutdown).

    Raises:
        None.

    Side Effects:
        Creates a ``Renderer``, runs the live viewer loop, and cleans up on exit
        or ``Ctrl+C``.

    Used By:
        ``if __name__ == "__main__":`` guard in ``renderer.py``.
    """
    args = _parse_args(argv)
    renderer = Renderer(
        scale=args.scale,
        resizable=not args.fixed,
        shm_name=args.shm_name,
        sem_free_name=args.sem_free_name,
        sem_ready_name=args.sem_ready_name,
    )
    try:
        renderer.run(timeout_ms=args.timeout_ms)
    except KeyboardInterrupt:
        renderer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
