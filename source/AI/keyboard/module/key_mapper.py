"""Maps physical keyboard keys to existing ``ControllerButton`` definitions.

Reuses ``ControllerButton``, ``empty_button_states``, and
``map_outputs_to_buttons`` directly from ``controller.module.button_mapper`` so
there is only one authoritative button enum and one normalization path in the
codebase.

Default bindings match both the C++ SDL keyboard mapping in ``source/Main.cpp``
and ``enum ControllerButton`` in ``source/Emulation/Controller.hpp``:

- ``K_LEFT``      -> ``BUTTON_LEFT``   (6)
- ``K_RIGHT``     -> ``BUTTON_RIGHT``  (7)
- ``K_DOWN``      -> ``BUTTON_DOWN``   (5)
- ``K_UP``        -> ``BUTTON_UP``     (4)
- ``K_x``         -> ``BUTTON_A``      (0)
- ``K_z``         -> ``BUTTON_B``      (1)
- ``K_RETURN``    -> ``BUTTON_START``  (3)
- ``K_BACKSPACE`` -> ``BUTTON_SELECT`` (2)

Keys are stored by their Pygame constant names so importing this module never
imports ``pygame``.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Sequence, Tuple, Union

from ...controller.module.button_mapper import (
    ControllerButton,
    empty_button_states,
    map_outputs_to_buttons,
)

KeyIdentifier = Union[str, int]
KeyBindingMap = Mapping[KeyIdentifier, ControllerButton]

# Reserved window-control keys handled exclusively by Renderer's DisplayWindow.
RESERVED_WINDOW_KEYS: Tuple[str, ...] = ("K_ESCAPE", "K_q")

# Default gameplay bindings matching source/Main.cpp and Controller.hpp.
DEFAULT_KEY_BINDINGS: Dict[str, ControllerButton] = {
    "K_LEFT": ControllerButton.BUTTON_LEFT,
    "K_RIGHT": ControllerButton.BUTTON_RIGHT,
    "K_DOWN": ControllerButton.BUTTON_DOWN,
    "K_UP": ControllerButton.BUTTON_UP,
    "K_x": ControllerButton.BUTTON_A,
    "K_z": ControllerButton.BUTTON_B,
    "K_RETURN": ControllerButton.BUTTON_START,
    "K_BACKSPACE": ControllerButton.BUTTON_SELECT,
}


def validate_key_bindings(key_bindings: KeyBindingMap) -> Dict[KeyIdentifier, ControllerButton]:
    """
    Validate a configurable key-to-``ControllerButton`` mapping table.

    Ensures every key identifier is a valid non-empty string constant name or
    integer key code, every target is an existing ``ControllerButton`` enum
    member, and reserved window-exit keys (``K_ESCAPE``, ``K_q``) are not
    accidentally bound as gameplay inputs.

    Args:
        key_bindings (KeyBindingMap): Mapping from Pygame key constant names
            (e.g. ``"K_x"``) or integer key codes to ``ControllerButton``.

    Returns:
        Dict[KeyIdentifier, ControllerButton]: Shallow validated copy so caller
        mutations cannot corrupt active keyboard bindings.

    Raises:
        ValueError: If a key identifier is invalid, targets a reserved window
            exit key, or maps to something other than a ``ControllerButton``.

    Side Effects:
        None.

    Used By:
        ``Keyboard.__init__()``:
        Verifies custom or default key maps before the main loop starts.
    """
    if not key_bindings:
        raise ValueError("key_bindings must contain at least one key mapping.")

    validated: Dict[KeyIdentifier, ControllerButton] = {}
    for key_id, button in key_bindings.items():
        if isinstance(key_id, bool) or not isinstance(key_id, (str, int)):
            raise ValueError(
                f"Key binding identifier must be a str or int, got {type(key_id).__name__}."
            )
        if isinstance(key_id, str):
            if not key_id.strip():
                raise ValueError("Key binding constant name must not be empty.")
            if key_id in RESERVED_WINDOW_KEYS:
                raise ValueError(
                    f"Key {key_id!r} is reserved for window exit and cannot be "
                    "bound as a gameplay input."
                )
        if not isinstance(button, ControllerButton):
            raise ValueError(
                f"Target for key {key_id!r} must be a ControllerButton, got {button!r}."
            )
        validated[key_id] = button

    return validated


def map_pressed_keys_to_buttons(
    resolved_bindings: Sequence[Tuple[int, ControllerButton]],
    is_pressed_fn: Callable[[int], bool],
) -> Tuple[int, ...]:
    """
    Convert currently pressed physical keys into normalized controller states.

    Evaluates **every** binding independently and OR-merges duplicates so:
    - Multiple simultaneous keys (e.g. Right + X) activate both buttons.
    - Multiple physical keys mapped to the same button work without conflict.
    - Any released key produces ``0`` automatically because the output starts
      from ``empty_button_states()``.

    Delegates final normalization to ``controller.module.button_mapper.map_outputs_to_buttons``
    to avoid duplicating validation logic.

    Args:
        resolved_bindings (Sequence[Tuple[int, ControllerButton]]): Pairs of
            ``(integer_key_code, ControllerButton)`` resolved for the active
            input backend.
        is_pressed_fn (Callable[[int], bool]): Predicate returning ``True`` if
            the given integer key code is currently held down.

    Returns:
        Tuple[int, ...]: Normalized 8-element tuple of ``0``/``1`` integers
        indexed by ``ControllerButton`` (0..7), ready for ``Controller.update()``.

    Raises:
        ValueError: If any target button index is invalid.

    Side Effects:
        Calls ``is_pressed_fn`` once per configured binding.

    Used By:
        ``Keyboard.get_pressed_buttons()``:
        Bridges raw pressed-key queries to the exact button tuple consumed by
        ``Controller.update()``.
    """
    button_dict: Dict[ControllerButton, int] = {
        button: int(default_val)
        for button, default_val in zip(ControllerButton, empty_button_states())
    }

    for key_code, button in resolved_bindings:
        if is_pressed_fn(key_code):
            button_dict[button] = 1

    return map_outputs_to_buttons(button_dict)
