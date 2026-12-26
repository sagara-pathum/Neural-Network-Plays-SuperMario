"""Public facade for reading physical keyboard inputs as NES controller states.

Provides a clean, reusable ``Keyboard`` interface that cooperates with the
renderer's existing Pygame window and outputs normalized 8-button tuples ready
for ``Controller.update()``. Never accesses shared memory or POSIX semaphores.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ..controller.module.button_mapper import ControllerButton, empty_button_states
from .api.keyboard_input import PygameKeyboardInput
from .module.key_mapper import (
    DEFAULT_KEY_BINDINGS,
    KeyBindingMap,
    map_pressed_keys_to_buttons,
    validate_key_bindings,
)


class Keyboard:
    """High-level keyboard input reader producing ``Controller.update()`` tuples.

    Reads the renderer's active Pygame keyboard state snapshot (without draining
    the event queue) and maps held gameplay keys to the existing
    ``ControllerButton`` indices using ``DEFAULT_KEY_BINDINGS`` or a custom
    user-supplied mapping.
    """

    def __init__(
        self,
        key_bindings: Optional[KeyBindingMap] = None,
        pygame_module: Optional[Any] = None,
    ) -> None:
        """
        Initialize keyboard input handling with validated key bindings.

        Args:
            key_bindings (Optional[KeyBindingMap]): Optional custom mapping from
                Pygame key constant names (e.g. ``"K_x"``) or integer key codes
                to ``ControllerButton``. Defaults to ``DEFAULT_KEY_BINDINGS``.
            pygame_module (Optional[Any]): Optional injected/mocked ``pygame``
                module for isolated unit tests.

        Returns:
            None.

        Raises:
            ValueError: If ``key_bindings`` is empty, targets a reserved window
                exit key (``K_ESCAPE``, ``K_q``), or maps to an invalid button.

        Side Effects:
            Stores validated bindings and creates a ``PygameKeyboardInput``
            helper without initializing Pygame or opening any window.

        Used By:
            ``AI/main.py`` and standalone manual-control scripts:
            Provides the single public entry point for physical keyboard play.
        """
        source_bindings = DEFAULT_KEY_BINDINGS if key_bindings is None else key_bindings
        self._key_bindings = validate_key_bindings(source_bindings)
        self._input = PygameKeyboardInput(pygame_module=pygame_module)
        self._resolved_bindings: Optional[Tuple[Tuple[int, ControllerButton], ...]] = None
        self._last_state: Tuple[int, ...] = empty_button_states()
        self._closed: bool = False

    @property
    def key_bindings(self) -> dict:
        """
        Return a copy of the active key-to-``ControllerButton`` bindings.

        Args:
            None.

        Returns:
            dict: Shallow copy of the configured key mapping table.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            Diagnostics, help overlays, and unit tests inspecting active bindings.
        """
        return dict(self._key_bindings)

    @property
    def is_closed(self) -> bool:
        """
        Report whether ``close()`` has been called on this keyboard instance.

        Args:
            None.

        Returns:
            bool: ``True`` after ``close()``; ``False`` while active.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            Callers checking keyboard lifecycle state.
        """
        return self._closed

    def __enter__(self) -> "Keyboard":
        """
        Enter context manager and return this active ``Keyboard`` instance.

        Args:
            None.

        Returns:
            Keyboard: This keyboard handler instance.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``with Keyboard() as keyboard:`` blocks for automatic teardown.
        """
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """
        Exit context manager and release keyboard resources cleanly.

        Args:
            exc_type (Any): Exception type if raised inside the block.
            exc (Any): Exception instance if any.
            tb (Any): Traceback object if any.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Calls ``close()`` to reset tracked button state and release handles.

        Used By:
            ``with Keyboard() as keyboard:`` blocks.
        """
        self.close()

    def _get_resolved_bindings(self) -> Tuple[Tuple[int, ControllerButton], ...]:
        """
        Lazily resolve symbolic key names into integer Pygame key codes once.

        Args:
            None.

        Returns:
            Tuple[Tuple[int, ControllerButton], ...]: Cached pairs of
            ``(key_code, ControllerButton)``.

        Raises:
            ImportError: If ``pygame`` is unavailable when resolving symbolic names.
            ValueError: If any key name is not a valid integer Pygame constant.

        Side Effects:
            Caches resolved pairs in ``self._resolved_bindings``.

        Used By:
            ``Keyboard.get_pressed_buttons()``:
            Avoids repeated ``getattr(pygame, ...)`` lookups every frame.
        """
        if self._resolved_bindings is None:
            self._resolved_bindings = self._input.resolve_key_codes(self._key_bindings)
        return self._resolved_bindings

    def get_pressed_buttons(self) -> Tuple[int, ...]:
        """
        Read currently held gameplay keys and return normalized button states.

        Must be called after ``renderer.process_events()`` so Pygame's internal
        key table reflects the latest OS key-down and key-up events. If the
        keyboard is closed, the display is not open, or the window lacks OS
        focus, returns all zeros so no buttons remain stuck.

        Args:
            None.

        Returns:
            Tuple[int, ...]: Normalized 8-element tuple of ``0``/``1`` integers
            ordered by ``ControllerButton`` (0..7), ready for ``Controller.update()``.

        Raises:
            ImportError: If ``pygame`` is not installed when reading live input.
            ValueError: If a configured symbolic key name is invalid.

        Side Effects:
            Updates ``self._last_state`` with the newly sampled button tuple.
            Does **not** consume Pygame events or touch shared memory.

        Used By:
            ``AI/main.py`` in ``manual`` control mode:
            Feeds live physical keyboard input directly into ``controller.update()``.
        """
        if self._closed:
            self._last_state = empty_button_states()
            return self._last_state

        pressed_snapshot = self._input.read_pressed_state()
        if pressed_snapshot is None:
            self._last_state = empty_button_states()
            return self._last_state

        resolved = self._get_resolved_bindings()
        self._last_state = map_pressed_keys_to_buttons(
            resolved,
            lambda key_code: self._input.is_key_pressed(pressed_snapshot, key_code),
        )
        return self._last_state

    def release_all(self) -> Tuple[int, ...]:
        """
        Reset tracked keyboard button state to all released (all zeros).

        Callers can pass the returned tuple to ``controller.update()`` (or call
        ``controller.release_all()``) to clear held buttons in the C++ game.

        Args:
            None.

        Returns:
            Tuple[int, ...]: Eight zeros matching ``ControllerButton`` indices 0..7.

        Raises:
            None.

        Side Effects:
            Resets ``self._last_state`` to all zeros.

        Used By:
            ``Keyboard.close()`` and shutdown/focus-loss handling in callers.
        """
        self._last_state = empty_button_states()
        return self._last_state

    def close(self) -> None:
        """
        Reset tracked button states and close the underlying keyboard reader.

        Does **not** shut down Pygame because the ``Renderer`` owns the window.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Calls ``release_all()``, marks this instance closed, and closes
            ``PygameKeyboardInput``.

        Used By:
            ``AI/main.py`` in its ``finally:`` cleanup block and ``__exit__()``.
        """
        self.release_all()
        self._closed = True
        self._input.close()


__all__ = ["Keyboard"]
