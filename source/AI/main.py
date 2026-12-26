"""Main entry point coordinating the Super Mario Bros AI loop.

Orchestrates the independent ``Renderer`` and ``Controller`` packages solely
through their public interfaces — no shared-memory, semaphore, or Pygame details
live in this file.

Single-producer, single-consumer (SPSC) guarantee:
    Each loop iteration calls ``renderer.read_frame()`` exactly once, then
    passes that exact same ``(240, 256)`` grayscale NumPy frame to both the
    neural network (``predict_action``) and the live viewer (``renderer.render``).
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional, Sequence

import numpy as np

from .controller.controller import Controller
from .renderer.renderer import Renderer


def predict_action(frame: np.ndarray) -> Sequence[float]:
    """
    Compute controller action scores from a single grayscale game frame.

    This placeholder hook preserves the expected neural network interface
    (input: ``(240, 256)`` ``uint8`` grayscale image; output: 8 values aligned
    with ``ControllerButton`` indices 0..7). Replace its body with your trained
    model's forward pass when running live inference.

    Args:
        frame (np.ndarray): Current ``(240, 256)`` ``np.uint8`` grayscale
            observation acquired from the game engine.

    Returns:
        Sequence[float]: Eight button activation values ordered as
        ``(A, B, SELECT, START, UP, DOWN, LEFT, RIGHT)``. Returns all zeros
        when no model is loaded so local keyboard play remains unaffected.

    Raises:
        None.

    Side Effects:
        None.

    Used By:
        ``run_application()``:
        Supplies the action vector forwarded to ``controller.update()``.
    """
    _ = frame
    return (0.0,) * 8


def _ensure_connected(
    renderer: Renderer,
    controller: Optional[Controller],
) -> bool:
    """
    Ensure required IPC channels are attached without blocking window events.

    Retries attachment transparently when the C++ game engine has not created
    its POSIX shared memory objects yet.

    Args:
        renderer (Renderer): Public renderer instance managing framebuffer IPC.
        controller (Optional[Controller]): Public controller instance, or
            ``None`` when running in viewer-only mode.

    Returns:
        bool: ``True`` if all active channels are connected; ``False`` if the
        application should keep waiting and retry on the next iteration.

    Raises:
        RuntimeError: If an attached segment fails header or size validation.

    Side Effects:
        Attempts to attach to shared memory and updates the waiting display
        when the game process is not yet running.

    Used By:
        ``run_application()``:
        Allows launching the Python app either before or after ``./build/smbc``.
    """
    if not renderer.is_connected:
        try:
            renderer.connect()
        except FileNotFoundError:
            renderer.show_waiting()
            time.sleep(0.1)
            return False

    if controller is not None and not controller.is_connected:
        try:
            controller.connect()
        except FileNotFoundError:
            time.sleep(0.05)
            return False

    return True


def run_application(
    scale: int = 3,
    timeout_ms: int = 50,
    view_only: bool = False,
    shm_name: Optional[str] = None,
    ctrl_shm_name: Optional[str] = None,
    action_threshold: float = 0.5,
) -> int:
    """
    Initialize components, execute the main AI/display loop, and clean up.

    Args:
        scale (int): Initial window scale factor applied to ``256x240``.
        timeout_ms (int): Frame read timeout in milliseconds per loop poll.
        view_only (bool): If ``True``, skip connecting/sending controller inputs.
        shm_name (Optional[str]): Optional override for framebuffer shm name.
        ctrl_shm_name (Optional[str]): Optional override for controller shm name.
        action_threshold (float): Threshold used by ``Controller`` for float
            neural network outputs (default ``0.5``).

    Returns:
        int: Process exit code (``0`` on clean shutdown).

    Raises:
        None (``KeyboardInterrupt`` is handled gracefully with resource cleanup).

    Side Effects:
        Opens the renderer window, connects to the game's shared memory IPC,
        sends controller updates (unless ``view_only``), releases all remote
        buttons on exit, and closes local handles without unlinking IPC objects.

    Used By:
        ``main()``:
        Central orchestration loop connecting frames, model inference,
        controller actions, and live display.
    """
    renderer_kwargs = {"scale": scale}
    if shm_name is not None:
        renderer_kwargs["shm_name"] = shm_name
    renderer = Renderer(**renderer_kwargs)

    controller: Optional[Controller] = None
    if not view_only:
        controller_kwargs = {"threshold": action_threshold}
        if ctrl_shm_name is not None:
            controller_kwargs["shm_name"] = ctrl_shm_name
        controller = Controller(**controller_kwargs)

    renderer.start()
    try:
        while renderer.process_events():
            if not _ensure_connected(renderer, controller):
                continue

            result = renderer.read_frame(timeout_ms=timeout_ms)
            if result is None:
                continue

            frame, frame_id = result

            if controller is not None:
                action = predict_action(frame)
                controller.update(action)

            renderer.render(frame, frame_id=frame_id)
    except KeyboardInterrupt:
        pass
    finally:
        if controller is not None:
            controller.release_all()
            controller.close()
        renderer.close()

    return 0


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse command-line options for launching ``AI/main.py``.

    Args:
        argv (Optional[list[str]]): Optional argument list; defaults to ``sys.argv``.

    Returns:
        argparse.Namespace: Parsed runtime configuration.

    Raises:
        SystemExit: On invalid arguments or ``--help``.

    Side Effects:
        May print usage text to stdout/stderr.

    Used By:
        ``main()``:
        Configures window scale, IPC names, timeout, and viewer-only mode.
    """
    parser = argparse.ArgumentParser(
        description="Run the Super Mario Bros AI loop (renderer + controller)."
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=3,
        help="Initial window scale factor (default: 3 -> 768x720).",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=50,
        help="Framebuffer read timeout per iteration in ms (default: 50).",
    )
    parser.add_argument(
        "--view-only",
        action="store_true",
        help="Render frames without sending controller inputs.",
    )
    parser.add_argument(
        "--shm-name",
        default=None,
        help="Optional override for the framebuffer POSIX shared memory name.",
    )
    parser.add_argument(
        "--ctrl-shm-name",
        default=None,
        help="Optional override for the controller POSIX shared memory name.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Activation threshold for float neural network outputs (default: 0.5).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """
    CLI entry point for the modular Super Mario Bros AI application.

    Args:
        argv (Optional[list[str]]): Optional CLI argument overrides.

    Returns:
        int: Process exit code (``0`` on clean shutdown).

    Raises:
        None.

    Side Effects:
        Starts and manages the full renderer + controller lifecycle.

    Used By:
        ``if __name__ == "__main__":`` guard when running ``python3 -m source.AI.main``
        or ``PYTHONPATH=source python3 -m AI.main``.
    """
    args = _parse_args(argv)
    return run_application(
        scale=args.scale,
        timeout_ms=args.timeout_ms,
        view_only=args.view_only,
        shm_name=args.shm_name,
        ctrl_shm_name=args.ctrl_shm_name,
        action_threshold=args.threshold,
    )


if __name__ == "__main__":
    sys.exit(main())
