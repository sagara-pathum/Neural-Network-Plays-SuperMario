"""Main entry point coordinating the Super Mario Bros AI loop.

Orchestrates the independent ``Renderer``, ``Controller``, and ``Keyboard``
packages solely through their public interfaces — no shared-memory, semaphore,
or Pygame details live in this file.

Control modes:
    - ``manual`` (default): Physical keyboard inputs read from the renderer's
      Pygame window are forwarded to ``Controller.update()``. ``predict_action``
      is **not** called.
    - ``ai``: ``predict_action(frame)`` produces the action vector forwarded to
      ``Controller.update()``. Keyboard gameplay keys are **not** read.

Single-producer, single-consumer (SPSC) guarantee:
    Each loop iteration calls ``renderer.read_frame()`` exactly once, then
    passes that exact same ``(240, 256)`` grayscale NumPy frame to the active
    control source (in ``ai`` mode) and the live viewer (``renderer.render``).
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional, Sequence

import numpy as np

from .controller.controller import Controller
from .keyboard.keyboard import Keyboard
from .renderer.renderer import Renderer

CONTROL_MODES = ("manual", "ai")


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


def select_button_states(
    mode: str,
    frame: np.ndarray,
    keyboard: Optional[Keyboard],
) -> Sequence[float | int]:
    """
    Choose the single button-state vector to send for the current frame.

    Keeps manual keyboard control and neural-network control strictly mutually
    exclusive so only one authoritative state is sent to ``Controller.update()``
    per iteration and new control modes can be added cleanly in one place.

    Args:
        mode (str): Active control mode (``"manual"`` or ``"ai"``).
        frame (np.ndarray): Current ``(240, 256)`` ``uint8`` grayscale frame.
        keyboard (Optional[Keyboard]): Active ``Keyboard`` instance (required
            in ``"manual"`` mode; unused in ``"ai"`` mode).

    Returns:
        Sequence[float | int]: Eight button states/scores aligned with
        ``ControllerButton`` indices 0..7.

    Raises:
        ValueError: If ``mode`` is unsupported or ``keyboard`` is missing in
            ``"manual"`` mode.

    Side Effects:
        Reads live keyboard state in ``"manual"`` mode, or invokes
        ``predict_action(frame)`` in ``"ai"`` mode.

    Used By:
        ``run_application()``:
        Separates control-source selection from the shared IPC update path.
    """
    if mode == "manual":
        if keyboard is None:
            raise ValueError("Keyboard instance is required in 'manual' mode.")
        return keyboard.get_pressed_buttons()
    if mode == "ai":
        return predict_action(frame)
    raise ValueError(f"Unsupported control mode: {mode!r} (expected one of {CONTROL_MODES})")


def run_application(
    mode: str = "manual",
    scale: int = 3,
    timeout_ms: int = 50,
    view_only: bool = False,
    shm_name: Optional[str] = None,
    ctrl_shm_name: Optional[str] = None,
    action_threshold: float = 0.5,
) -> int:
    """
    Initialize components, execute the main control/display loop, and clean up.

    Args:
        mode (str): Control mode — ``"manual"`` (keyboard) or ``"ai"`` (neural
            network via ``predict_action``). Defaults to ``"manual"``.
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
        ValueError: If ``mode`` is not one of ``CONTROL_MODES``.

    Side Effects:
        Opens the renderer window, connects to the game's shared memory IPC,
        reads keyboard input (in ``manual`` mode) or runs ``predict_action``
        (in ``ai`` mode), sends one ``Controller.update()`` per frame (unless
        ``view_only``), releases all remote buttons on exit with a short
        timeout, and closes all local handles without unlinking IPC objects.

    Used By:
        ``main()``:
        Central orchestration loop connecting frames, input source selection,
        controller actions, and live display.
    """
    if mode not in CONTROL_MODES:
        raise ValueError(f"Unsupported control mode: {mode!r} (expected one of {CONTROL_MODES})")

    renderer_kwargs = {"scale": scale}
    if shm_name is not None:
        renderer_kwargs["shm_name"] = shm_name
    renderer = Renderer(**renderer_kwargs)

    controller: Optional[Controller] = None
    keyboard: Optional[Keyboard] = None
    if not view_only:
        controller_kwargs = {"threshold": action_threshold}
        if ctrl_shm_name is not None:
            controller_kwargs["shm_name"] = ctrl_shm_name
        controller = Controller(**controller_kwargs)
        if mode == "manual":
            keyboard = Keyboard()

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
                button_states = select_button_states(mode, frame, keyboard)
                controller.update(button_states)

            renderer.render(frame, frame_id=frame_id)
    except KeyboardInterrupt:
        pass
    finally:
        # Release any held remote buttons before tearing down handles so Mario
        # stops immediately when the Python window closes (Esc, q, close, Ctrl+C).
        if controller is not None:
            controller.release_all(timeout_ms=100)
            controller.close()
        if keyboard is not None:
            keyboard.close()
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
        description="Run the Super Mario Bros Python app (manual keyboard or AI mode)."
    )
    parser.add_argument(
        "--mode",
        choices=CONTROL_MODES,
        default="manual",
        help="Control source: 'manual' (keyboard) or 'ai' (neural network). Default: manual.",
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
        mode=args.mode,
        scale=args.scale,
        timeout_ms=args.timeout_ms,
        view_only=args.view_only,
        shm_name=args.shm_name,
        ctrl_shm_name=args.ctrl_shm_name,
        action_threshold=args.threshold,
    )


if __name__ == "__main__":
    sys.exit(main())
