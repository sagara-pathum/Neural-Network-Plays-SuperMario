"""Rolling FPS counter and frame statistics tracker."""

from __future__ import annotations

import time


class FpsTracker:
    """Computes rolling frames-per-second statistics over a fixed time window."""

    def __init__(self, window_seconds: float = 0.5) -> None:
        """
        Initialize the FPS tracker.

        Args:
            window_seconds (float): Sampling interval in seconds over which
                measured frames are averaged before updating ``fps`` (default ``0.5``).

        Returns:
            None.

        Raises:
            ValueError: If ``window_seconds`` is not positive.

        Side Effects:
            None.

        Used By:
            ``Renderer.__init__()``:
            Provides live throughput metrics displayed in the viewer window
            title without coupling timing logic to Pygame.
        """
        if window_seconds <= 0.0:
            raise ValueError(f"window_seconds must be positive, got {window_seconds}")

        self.window_seconds = window_seconds
        self._window_start: float = time.monotonic()
        self._window_frames: int = 0
        self._total_frames: int = 0
        self._fps: float = 0.0

    @property
    def fps(self) -> float:
        """
        Return the most recently computed rolling FPS estimate.

        Args:
            None.

        Returns:
            float: Frames per second averaged over the last completed window.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``Renderer.render()`` and diagnostics:
            Reads the smoothed FPS figure to display in the window caption.
        """
        return self._fps

    @property
    def total_frames(self) -> int:
        """
        Return the total number of frames recorded since initialization or reset.

        Args:
            None.

        Returns:
            int: Monotonic count of recorded frames.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            Diagnostics and unit tests:
            Tracks overall rendered frame count.
        """
        return self._total_frames

    def reset(self) -> None:
        """
        Clear accumulated frame counts and restart the timing window.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Resets internal counters and records the current monotonic timestamp.

        Used By:
            ``Renderer.start()``:
            Prevents idle time before window startup from skewing the first FPS
            measurement.
        """
        self._window_start = time.monotonic()
        self._window_frames = 0
        self._total_frames = 0
        self._fps = 0.0

    def tick(self) -> float:
        """
        Record one rendered frame and update the rolling FPS if the window elapsed.

        Args:
            None.

        Returns:
            float: Latest rolling FPS estimate.

        Raises:
            None.

        Side Effects:
            Increments internal frame counters and may reset the current window
            timestamp when ``window_seconds`` has elapsed.

        Used By:
            ``Renderer.render()``:
            Called once per displayed frame to keep the live FPS readout current.
        """
        self._window_frames += 1
        self._total_frames += 1

        now = time.monotonic()
        elapsed = now - self._window_start
        if elapsed >= self.window_seconds:
            self._fps = self._window_frames / elapsed
            self._window_frames = 0
            self._window_start = now
        return self._fps
