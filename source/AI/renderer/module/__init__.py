"""Internal display, frame processing, and FPS modules for the renderer."""

from .display import DisplayWindow
from .fps import FpsTracker
from .frame_processor import compute_fit_rect, grayscale_to_rgb, validate_frame

__all__ = [
    "DisplayWindow",
    "FpsTracker",
    "validate_frame",
    "grayscale_to_rgb",
    "compute_fit_rect",
]
