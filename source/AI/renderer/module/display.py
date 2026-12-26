"""Pygame display window wrapper with crisp nearest-neighbor scaling.

Imports ``pygame`` lazily inside ``open()`` so importing framebuffer IPC or
frame-processing modules never initializes SDL or requires a display server.
"""

from __future__ import annotations

import time
from typing import Any, Optional, Tuple

import numpy as np

from ..api.shared_memory import SFB_HEIGHT, SFB_WIDTH
from .frame_processor import compute_fit_rect, grayscale_to_rgb


class DisplayWindow:
    """Manages a resizable Pygame window for displaying grayscale NES frames."""

    def __init__(
        self,
        scale: int = 3,
        title: str = "SMBC AI Framebuffer",
        resizable: bool = True,
        target_fps: int = 60,
        title_update_interval: float = 0.25,
    ) -> None:
        """
        Configure a Pygame display window without opening it yet.

        Args:
            scale (int): Initial integer scale factor applied to ``256x240``
                (default ``3`` -> ``768x720``).
            title (str): Base window title prefix.
            resizable (bool): Whether the window can be resized interactively.
            target_fps (int): Idle polling frame-rate cap used by ``idle_tick()``.
            title_update_interval (float): Minimum seconds between non-forced
                window caption updates to avoid excessive X11 traffic.

        Returns:
            None.

        Raises:
            ValueError: If ``scale < 1`` or ``target_fps < 1``.

        Side Effects:
            None (``pygame`` is imported lazily during ``open()``).

        Used By:
            ``Renderer.__init__()``:
            Isolates all SDL/Pygame window management behind a simple interface.
        """
        if scale < 1:
            raise ValueError(f"scale must be >= 1, got {scale}")
        if target_fps < 1:
            raise ValueError(f"target_fps must be >= 1, got {target_fps}")

        self.scale = scale
        self.base_title = title
        self.resizable = resizable
        self.target_fps = target_fps
        self.title_update_interval = title_update_interval

        self._pygame: Any = None
        self._window_size: Tuple[int, int] = (SFB_WIDTH * scale, SFB_HEIGHT * scale)
        self._screen: Any = None
        self._clock: Any = None
        self._last_title_update: float = 0.0
        self._running: bool = False

    @property
    def is_open(self) -> bool:
        """
        Report whether the Pygame display window is currently open.

        Args:
            None.

        Returns:
            bool: ``True`` if ``open()`` has initialized the display surface.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``Renderer.start()``, ``Renderer.render()``, and ``Renderer.close()``:
            Guards display operations against uninitialized or closed windows.
        """
        return self._screen is not None

    def open(self) -> None:
        """
        Lazily import Pygame, initialize video, and create the display window.

        Args:
            None.

        Returns:
            None.

        Raises:
            ImportError: If ``pygame`` is not installed in the active environment.
            RuntimeError: If Pygame display initialization fails.

        Side Effects:
            Imports ``pygame``, initializes SDL subsystems, and opens an OS window.

        Used By:
            ``Renderer.start()``:
            Creates the visible viewer window only when rendering is requested.
        """
        if self._screen is not None:
            return

        import pygame  # Lazy import keeps headless IPC/ML imports display-free.

        self._pygame = pygame
        pygame.init()
        flags = pygame.RESIZABLE if self.resizable else 0
        self._screen = pygame.display.set_mode(self._window_size, flags)
        self._clock = pygame.time.Clock()
        self._last_title_update = 0.0
        self._running = True
        self.set_title(f"{self.base_title} | Waiting for stream...", force=True)

    def poll_events(self) -> bool:
        """
        Process window close, quit key (``Esc`` / ``q``), and resize events.

        Args:
            None.

        Returns:
            bool: ``True`` if the window should stay open; ``False`` if the user
            requested exit via window close button, ``Esc``, or ``q``.

        Raises:
            None.

        Side Effects:
            Drains the Pygame event queue and updates the display surface size
            when ``VIDEORESIZE`` is received on a resizable window.

        Used By:
            ``Renderer.process_events()``:
            Keeps the window responsive and lets the main loop exit cleanly.
        """
        if self._screen is None or self._pygame is None:
            return False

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

    def set_title(self, text: str, force: bool = False) -> None:
        """
        Update the OS window title, throttled to reduce window-manager churn.

        Args:
            text (str): Full window caption string to display.
            force (bool): If ``True``, bypass ``title_update_interval`` throttling.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Sends a title-update request to the window manager via Pygame.

        Used By:
            ``DisplayWindow.open()``, ``show_waiting()``, and ``Renderer.render()``:
            Shows live ``frame_id``, FPS, or connection status in the title bar.
        """
        if self._screen is None or self._pygame is None:
            return

        now = time.monotonic()
        if force or (now - self._last_title_update) >= self.title_update_interval:
            self._pygame.display.set_caption(text)
            self._last_title_update = now

    def show_waiting(self, shm_name: str) -> None:
        """
        Fill the window with a dark idle background while waiting for the game.

        Args:
            shm_name (str): Shared memory name shown in the waiting caption.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Clears and flips the display surface and updates the window title.

        Used By:
            ``Renderer.show_waiting()`` and ``Renderer.run()``:
            Provides visual feedback when the viewer starts before ``smbc``.
        """
        if self._screen is None or self._pygame is None:
            return

        self._screen.fill((18, 18, 18))
        self._pygame.display.flip()
        self.set_title(f"{self.base_title} | Waiting for {shm_name}...")

    def draw_frame(self, frame: np.ndarray) -> None:
        """
        Render a validated ``(240, 256)`` grayscale frame with sharp pixel scaling.

        Uses ``pygame.transform.scale`` (nearest-neighbor sampling) rather than
        bilinear smoothing so retro pixel edges remain crisp at any window size.

        Args:
            frame (np.ndarray): ``(240, 256)`` ``np.uint8`` grayscale image.

        Returns:
            None.

        Raises:
            RuntimeError: If the display window has not been opened.
            ValueError: If ``frame`` fails validation during RGB conversion.

        Side Effects:
            Updates the OS window contents and flips the display buffer.

        Used By:
            ``Renderer.render()``:
            Performs the actual blit and aspect-ratio-preserving presentation.
        """
        if self._screen is None or self._pygame is None:
            raise RuntimeError("DisplayWindow is not open. Call open() first.")

        pg = self._pygame
        rgb = grayscale_to_rgb(frame)
        src_surface = pg.image.frombuffer(rgb, (SFB_WIDTH, SFB_HEIGHT), "RGB")

        win_w, win_h = self._screen.get_size()
        offset_x, offset_y, dst_w, dst_h = compute_fit_rect(
            win_w, win_h, SFB_WIDTH, SFB_HEIGHT
        )

        self._screen.fill((0, 0, 0))
        if (dst_w, dst_h) == (SFB_WIDTH, SFB_HEIGHT):
            self._screen.blit(src_surface, (offset_x, offset_y))
        else:
            scaled = pg.transform.scale(src_surface, (dst_w, dst_h))
            self._screen.blit(scaled, (offset_x, offset_y))
        pg.display.flip()

    def idle_tick(self) -> None:
        """
        Limit CPU usage when no new framebuffer frame arrived during a poll.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Sleeps briefly via Pygame's frame clock to stay near ``target_fps``.

        Used By:
            ``Renderer.run()``:
            Prevents busy-waiting when the C++ game process is paused or exited.
        """
        if self._clock is not None:
            self._clock.tick(self.target_fps)

    def close(self) -> None:
        """
        Close the display window and shut down Pygame subsystems cleanly.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Destroys the OS window and releases SDL resources initialized by Pygame.

        Used By:
            ``Renderer.close()``:
            Ensures clean window teardown on exit or exception.
        """
        if self._screen is not None and self._pygame is not None:
            self._pygame.quit()
            self._screen = None
            self._clock = None
        self._running = False
