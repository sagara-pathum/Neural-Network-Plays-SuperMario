"""Low-level physical keyboard state reader backed by Pygame.

Important architectural constraint:
    This module **never** calls ``pygame.event.get()`` or ``pygame.event.pump()``
    so it never competes with ``renderer/module/display.py`` over the shared
    Pygame/SDL event queue. Instead, ``DisplayWindow.poll_events()`` drains the
    event queue (handling ``QUIT``, ``Esc``, ``q``, and ``VIDEORESIZE`` and
    updating SDL's internal key table), and this module reads the resulting
    live snapshot via ``pygame.key.get_pressed()``.

``pygame`` is imported lazily so importing ``source.AI.keyboard`` works in
headless environments without initializing SDL or requiring a display server.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

KeyCodeMap = Mapping[Union[int, str], Any]


def _import_pygame() -> Any:
    """
    Lazily import the ``pygame`` module when low-level input is first needed.

    Args:
        None.

    Returns:
        Any: The imported ``pygame`` module object.

    Raises:
        ImportError: If ``pygame`` is not installed in the active environment.

    Side Effects:
        Loads ``pygame`` into ``sys.modules`` on first call; does not call
        ``pygame.init()`` or open any window.

    Used By:
        ``is_pygame_keyboard_ready()`` and ``PygameKeyboardInput``:
        Keeps module-level imports free of Pygame so non-GUI code and unit
        tests can import the keyboard package safely.
    """
    import pygame

    return pygame


def is_pygame_keyboard_ready(pg: Optional[Any] = None) -> bool:
    """
    Check whether Pygame and its display subsystem are initialized for key reads.

    Pygame's ``key.get_pressed()`` requires an initialized display window
    (which receives OS keyboard focus). Calling it before ``Renderer.start()``
    or after ``Renderer.close()`` would raise ``pygame.error`` or return stale
    data.

    Args:
        pg (Optional[Any]): Optional already-imported ``pygame`` module (useful
            for dependency injection in tests). If ``None``, imports lazily.

    Returns:
        bool: ``True`` if both ``pygame.get_init()`` and
        ``pygame.display.get_init()`` report initialized; ``False`` otherwise.

    Raises:
        None (returns ``False`` if ``pygame`` is unavailable).

    Side Effects:
        May lazily import ``pygame`` if ``pg`` is ``None``.

    Used By:
        ``PygameKeyboardInput.read_pressed_state()`` and
        ``PygameKeyboardInput.resolve_key_codes()``:
        Prevents errors when keyboard polling runs before window open or after
        window shutdown.
    """
    try:
        module = _import_pygame() if pg is None else pg
        return bool(module.get_init() and module.display.get_init())
    except Exception:
        return False


class PygameKeyboardInput:
    """Reads live physical key states from Pygame without consuming events."""

    def __init__(self, pygame_module: Optional[Any] = None) -> None:
        """
        Prepare a low-level Pygame keyboard reader.

        Args:
            pygame_module (Optional[Any]): Optional pre-imported or mocked
                ``pygame`` module for testing without a live display. If
                ``None``, ``pygame`` is imported lazily on first read.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Stores a reference to ``pygame_module`` if provided; does not
            initialize SDL or open any window.

        Used By:
            ``Keyboard.__init__()``:
            Isolates all Pygame keyboard calls inside ``keyboard/api/`` so
            higher layers remain decoupled from the underlying input library.
        """
        self._pygame: Optional[Any] = pygame_module
        self._closed: bool = False

    def _get_pygame(self) -> Any:
        """
        Return the cached ``pygame`` module, importing it lazily on first use.

        Args:
            None.

        Returns:
            Any: The active ``pygame`` module object (real or injected mock).

        Raises:
            ImportError: If ``pygame`` is not installed and no mock was injected.

        Side Effects:
            Caches the imported ``pygame`` module on ``self._pygame``.

        Used By:
            ``read_pressed_state()`` and ``resolve_key_codes()``:
            Avoids repeated import lookups on every game frame.
        """
        if self._pygame is None:
            self._pygame = _import_pygame()
        return self._pygame

    def resolve_key_codes(self, key_map: Mapping[Union[str, int], Any]) -> Tuple[Tuple[int, Any], ...]:
        """
        Resolve symbolic Pygame key constant names (e.g. ``"K_x"``) to integer codes.

        Keeping the default mapping symbolic in ``key_mapper.py`` avoids
        importing ``pygame`` at module load time while still resolving fast
        integer scancode indices once Pygame is active.

        Args:
            key_map (Mapping[Union[str, int], Any]): Mapping from Pygame key
                constant names (``"K_RIGHT"``) or integer key codes to values
                (typically ``ControllerButton`` entries).

        Returns:
            Tuple[Tuple[int, Any], ...]: Resolved ``(key_code, target)`` pairs.

        Raises:
            ImportError: If ``pygame`` is unavailable and symbolic names must be
                resolved.
            ValueError: If a symbolic key name does not exist on ``pygame``.

        Side Effects:
            May lazily import ``pygame`` if symbolic names are present.

        Used By:
            ``Keyboard._get_resolved_bindings()``:
            Translates human-readable/configurable key bindings into integer
            indices compatible with ``pygame.key.get_pressed()``.
        """
        resolved = []
        pg: Optional[Any] = None

        for key_id, target in key_map.items():
            if isinstance(key_id, int) and not isinstance(key_id, bool):
                resolved.append((key_id, target))
            elif isinstance(key_id, str):
                if pg is None:
                    pg = self._get_pygame()
                if not hasattr(pg, key_id):
                    raise ValueError(f"Unknown Pygame key constant: {key_id!r}")
                code = getattr(pg, key_id)
                if not isinstance(code, int):
                    raise ValueError(f"Pygame attribute {key_id!r} is not an integer key code.")
                resolved.append((code, target))
            else:
                raise ValueError(f"Unsupported key identifier type: {type(key_id).__name__}")

        return tuple(resolved)

    def read_pressed_state(self) -> Optional[Sequence[bool]]:
        """
        Read the current snapshot of all physical keyboard keys from Pygame.

        Does **not** call ``pygame.event.get()`` so the renderer keeps sole
        ownership of the Pygame event queue. Also checks ``pygame.key.get_focused()``
        so switching focus away from the Python window (e.g. Alt-Tab) returns
        ``None`` rather than leaving previously held keys stuck.

        Args:
            None.

        Returns:
            Optional[Sequence[bool]]: Pygame ``ScancodeWrapper`` (or mock
            sequence/mapping indexed by key code) when the display is active
            and focused; ``None`` if closed, uninitialized, or unfocused.

        Raises:
            None (unexpected Pygame shutdown states gracefully return ``None``).

        Side Effects:
            May lazily import ``pygame`` on first call. Does **not** modify or
            drain the Pygame event queue.

        Used By:
            ``Keyboard.get_pressed_buttons()``:
            Provides the raw live key-state table mapped into NES controller
            button states once per loop iteration.
        """
        if self._closed:
            return None

        pg = self._get_pygame()
        if not is_pygame_keyboard_ready(pg):
            return None

        # When the OS window loses focus, SDL may not deliver key-up events.
        # Returning None releases all gameplay buttons cleanly instead of
        # letting Mario keep running off a ledge while the user is in another app.
        if hasattr(pg.key, "get_focused") and not pg.key.get_focused():
            return None

        return pg.key.get_pressed()

    def is_key_pressed(self, pressed_state: Sequence[bool], key_code: int) -> bool:
        """
        Safely query whether a specific key code is held in a pressed-key snapshot.

        Handles both Pygame's ``ScancodeWrapper`` (indexed by ``K_*`` constants)
        and dict/sequence mocks used in unit tests without throwing ``IndexError``.

        Args:
            pressed_state (Sequence[bool]): Snapshot returned by
                ``read_pressed_state()``.
            key_code (int): Integer Pygame key constant code.

        Returns:
            bool: ``True`` if the key is currently pressed; ``False`` otherwise.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``Keyboard.get_pressed_buttons()``:
            Checks each configured gameplay key simultaneously so multi-key
            combinations (such as Right + X) register together.
        """
        if isinstance(pressed_state, Mapping):
            return bool(pressed_state.get(key_code, False))

        try:
            return bool(pressed_state[key_code])
        except (IndexError, KeyError):
            return False

    def close(self) -> None:
        """
        Mark this keyboard reader closed and release cached module references.

        Does **not** call ``pygame.quit()`` because the ``Renderer`` owns the
        Pygame display lifecycle.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Marks ``self._closed = True`` so subsequent reads return ``None``,
            and drops the cached ``pygame`` reference.

        Used By:
            ``Keyboard.close()``:
            Ensures clean teardown without interfering with renderer shutdown.
        """
        self._closed = True
        self._pygame = None
