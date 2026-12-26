"""Frame validation and pixel-format conversion helpers for display."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ..api.shared_memory import SFB_HEIGHT, SFB_WIDTH


def validate_frame(frame: np.ndarray) -> bool:
    """
    Validate a grayscale framebuffer image before passing it to the display.

    Args:
        frame (np.ndarray): Candidate grayscale framebuffer image. Expected
            shape is ``(240, 256)`` (height, width) with dtype ``np.uint8``.

    Returns:
        bool: ``True`` if ``frame`` has the expected type, shape, and dtype.

    Raises:
        ValueError: If ``frame`` is not a NumPy array, has incorrect
            dimensions, or does not use ``np.uint8``.

    Side Effects:
        None.

    Used By:
        ``Renderer.render()``:
        Ensures that only valid NES framebuffer images enter the RGB conversion
        and Pygame rendering pipeline.
    """
    if not isinstance(frame, np.ndarray):
        raise ValueError(f"Expected numpy.ndarray frame, got {type(frame).__name__}")
    if frame.shape != (SFB_HEIGHT, SFB_WIDTH) or frame.dtype != np.uint8:
        raise ValueError(
            f"Expected frame shape ({SFB_HEIGHT}, {SFB_WIDTH}) and dtype uint8, "
            f"got {frame.shape} and {frame.dtype}"
        )
    return True


def grayscale_to_rgb(frame: np.ndarray) -> np.ndarray:
    """
    Expand a 2D ``(H, W)`` grayscale frame into a contiguous ``(H, W, 3)`` RGB image.

    Pygame's ``image.frombuffer(..., "RGB")`` expects packed 3-byte RGB pixels
    in contiguous row-major HWC order rather than a single-channel array.
    ``np.repeat`` duplicates each luminance byte across R, G, and B channels
    and guarantees a C-contiguous buffer without an extra transpose step.

    Args:
        frame (np.ndarray): Validated ``(240, 256)`` ``np.uint8`` grayscale frame.

    Returns:
        np.ndarray: C-contiguous ``(240, 256, 3)`` ``np.uint8`` RGB image.

    Raises:
        ValueError: If ``frame`` fails ``validate_frame()``.

    Side Effects:
        Allocates a new ``240 x 256 x 3`` (184,320-byte) NumPy array.

    Used By:
        ``DisplayWindow.draw_frame()``:
        Converts the emulator's 8-bit grayscale buffer into the packed RGB
        buffer format required by Pygame.
    """
    validate_frame(frame)
    return np.ascontiguousarray(np.repeat(frame[:, :, None], 3, axis=2))


def compute_fit_rect(
    window_width: int,
    window_height: int,
    frame_width: int = SFB_WIDTH,
    frame_height: int = SFB_HEIGHT,
) -> Tuple[int, int, int, int]:
    """
    Compute a centered, aspect-ratio-preserving destination rectangle.

    Calculates the largest scale factor that fits the native frame completely
    inside the current window without clipping or stretching, leaving equal
    letterbox or pillarbox bars on the unused axis.

    Args:
        window_width (int): Current display window width in pixels.
        window_height (int): Current display window height in pixels.
        frame_width (int): Source frame width in pixels (default ``256``).
        frame_height (int): Source frame height in pixels (default ``240``).

    Returns:
        Tuple[int, int, int, int]: ``(offset_x, offset_y, dst_width, dst_height)``
        in window pixel coordinates.

    Raises:
        ValueError: If any dimension is non-positive.

    Side Effects:
        None.

    Used By:
        ``DisplayWindow.draw_frame()``:
        Determines where and how large to draw the scaled NES frame when the
        user resizes the window.
    """
    if window_width <= 0 or window_height <= 0 or frame_width <= 0 or frame_height <= 0:
        raise ValueError(
            "Window and frame dimensions must be positive, got "
            f"window=({window_width}, {window_height}), frame=({frame_width}, {frame_height})"
        )

    scale = min(window_width / frame_width, window_height / frame_height)
    dst_w = max(1, int(round(frame_width * scale)))
    dst_h = max(1, int(round(frame_height * scale)))
    offset_x = (window_width - dst_w) // 2
    offset_y = (window_height - dst_h) // 2
    return offset_x, offset_y, dst_w, dst_h
