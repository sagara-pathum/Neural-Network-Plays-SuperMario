"""Button mapping and validation helpers for the controller package."""

from __future__ import annotations

from enum import IntEnum
from typing import Dict, Mapping, Sequence, Tuple, Union

from ..api.shared_controls import SC_BUTTON_COUNT


class ControllerButton(IntEnum):
    """NES controller button indices matching ``enum ControllerButton`` in C++.

    Matches ``source/Emulation/Controller.hpp`` and ``source/Util/SharedControls.h``
    verbatim so array indices align directly with ``Controller::buttonStates[8]``.
    """

    BUTTON_A = 0
    BUTTON_B = 1
    BUTTON_SELECT = 2
    BUTTON_START = 3
    BUTTON_UP = 4
    BUTTON_DOWN = 5
    BUTTON_LEFT = 6
    BUTTON_RIGHT = 7


# Canonical lowercase aliases for convenient dict-based inputs from agents/tests.
BUTTON_NAME_MAP: Dict[str, ControllerButton] = {
    "a": ControllerButton.BUTTON_A,
    "b": ControllerButton.BUTTON_B,
    "select": ControllerButton.BUTTON_SELECT,
    "start": ControllerButton.BUTTON_START,
    "up": ControllerButton.BUTTON_UP,
    "down": ControllerButton.BUTTON_DOWN,
    "left": ControllerButton.BUTTON_LEFT,
    "right": ControllerButton.BUTTON_RIGHT,
    "button_a": ControllerButton.BUTTON_A,
    "button_b": ControllerButton.BUTTON_B,
    "button_select": ControllerButton.BUTTON_SELECT,
    "button_start": ControllerButton.BUTTON_START,
    "button_up": ControllerButton.BUTTON_UP,
    "button_down": ControllerButton.BUTTON_DOWN,
    "button_left": ControllerButton.BUTTON_LEFT,
    "button_right": ControllerButton.BUTTON_RIGHT,
}

ButtonInput = Union[
    Sequence[Union[int, float, bool]],
    Mapping[Union[ControllerButton, str, int], Union[int, float, bool]],
    int,
]


def empty_button_states() -> Tuple[int, ...]:
    """
    Create an all-released 8-button controller state tuple.

    Args:
        None.

    Returns:
        Tuple[int, ...]: Eight zeros matching ``ControllerButton`` indices 0..7.

    Raises:
        None.

    Side Effects:
        None.

    Used By:
        ``Controller.release_all()`` and default neural-network action stubs:
        Provides a clean neutral controller input.
    """
    return (0,) * SC_BUTTON_COUNT


def validate_button_states(button_states: Sequence[int | bool]) -> Tuple[int, ...]:
    """
    Validate and normalize an 8-element button state sequence to ``0``/``1`` ints.

    Args:
        button_states (Sequence[int | bool]): Sequence containing exactly 8
            button entries indexed by ``ControllerButton`` (0..7).

    Returns:
        Tuple[int, ...]: Normalized tuple of 8 integers, each strictly ``0`` or ``1``.

    Raises:
        ValueError: If ``button_states`` does not have length ``8``.

    Side Effects:
        None.

    Used By:
        ``map_outputs_to_buttons()`` and ``Controller.update()``:
        Guarantees the shared-memory writer always receives valid normalized data.
    """
    if len(button_states) != SC_BUTTON_COUNT:
        raise ValueError(
            f"Expected {SC_BUTTON_COUNT} button states matching ControllerButton "
            f"(0..{SC_BUTTON_COUNT - 1}), got {len(button_states)}."
        )
    return tuple(1 if value else 0 for value in button_states)


def pack_bitmask(button_states: Sequence[int | bool]) -> int:
    """
    Pack an 8-element button state sequence into a bitmask matching ``sc_pack_bitmask``.

    Args:
        button_states (Sequence[int | bool]): Sequence of 8 button states.

    Returns:
        int: Bitmask where bit ``(1 << button)`` is set for each pressed button.

    Raises:
        ValueError: If ``len(button_states) != 8``.

    Side Effects:
        None.

    Used By:
        Diagnostics, logging, and unit tests comparing Python and C bitmasks.
    """
    normalized = validate_button_states(button_states)
    mask = 0
    for index, pressed in enumerate(normalized):
        if pressed:
            mask |= 1 << index
    return mask


def unpack_bitmask(mask: int) -> Tuple[int, ...]:
    """
    Unpack an 8-bit controller bitmask matching ``sc_unpack_bitmask`` in C.

    Args:
        mask (int): Integer bitmask in range ``0..255`` where bit
            ``(1 << button)`` represents ``ControllerButton(button)``.

    Returns:
        Tuple[int, ...]: Normalized 8-element tuple of ``0``/``1`` button states.

    Raises:
        ValueError: If ``mask`` is outside ``0..255``.

    Side Effects:
        None.

    Used By:
        ``map_outputs_to_buttons()``:
        Supports compact integer bitmask inputs alongside vectors and dicts.
    """
    if mask < 0 or mask > 0xFF:
        raise ValueError(f"Button bitmask must be in range 0..255, got {mask}")
    return tuple(1 if (mask & (1 << idx)) else 0 for idx in range(SC_BUTTON_COUNT))


def map_outputs_to_buttons(
    outputs: ButtonInput,
    threshold: float = 0.5,
) -> Tuple[int, ...]:
    """
    Convert neural network predictions or symbolic button inputs to NES states.

    Supports three input representations so agents can evolve without changing
    ``Controller.update()``:

    1. **Mapping** (e.g. ``{ControllerButton.BUTTON_RIGHT: 1, "a": True}`` or
       ``{"right": 0.85}``): sets referenced buttons using ``threshold`` for floats.
    2. **Integer bitmask** (``0..255``): unpacked bit-for-bit using ``unpack_bitmask()``.
    3. **8-element sequence / NumPy vector** (logits, probabilities, or bools):
       index ``i`` maps directly to ``ControllerButton(i)``; numeric floats are
       thresholded at ``value >= threshold`` (default ``0.5``), while ``bool``
       and ``int`` values are evaluated by truthiness.

    Args:
        outputs (ButtonInput): Raw prediction vector, button mapping, or bitmask.
        threshold (float): Activation threshold applied to floating-point outputs
            (default ``0.5``).

    Returns:
        Tuple[int, ...]: Normalized 8-element tuple of ``0``/``1`` integers
        ordered by ``ControllerButton`` (0..7).

    Raises:
        ValueError: If a sequence length is not 8, a mapping key is unknown or
            out of range, or a bitmask is outside ``0..255``.
        TypeError: If ``outputs`` is not a supported type.

    Side Effects:
        None.

    Used By:
        ``Controller.update()``:
        Translates raw neural network predictions into the exact 8-byte button
        array expected by ``SharedControls.c`` and ``Emulation/Controller.hpp``.
    """
    if isinstance(outputs, bool):
        raise TypeError("A single bool is not a valid controller state; pass 8 values, a dict, or a bitmask.")

    if isinstance(outputs, int):
        return unpack_bitmask(outputs)

    if isinstance(outputs, Mapping):
        state = [0] * SC_BUTTON_COUNT
        for key, raw_value in outputs.items():
            if isinstance(key, ControllerButton):
                idx = int(key)
            elif isinstance(key, int):
                if key < 0 or key >= SC_BUTTON_COUNT:
                    raise ValueError(
                        f"Button index {key} out of range 0..{SC_BUTTON_COUNT - 1}."
                    )
                idx = key
            elif isinstance(key, str):
                normalized_key = key.strip().lower()
                if normalized_key not in BUTTON_NAME_MAP:
                    raise ValueError(f"Unknown controller button name: {key!r}")
                idx = int(BUTTON_NAME_MAP[normalized_key])
            else:
                raise ValueError(f"Unsupported button key type: {type(key).__name__}")

            if isinstance(raw_value, float):
                state[idx] = 1 if raw_value >= threshold else 0
            else:
                state[idx] = 1 if raw_value else 0
        return tuple(state)

    try:
        length = len(outputs)
    except TypeError as exc:
        raise TypeError(
            f"Unsupported controller output type: {type(outputs).__name__}"
        ) from exc

    if length != SC_BUTTON_COUNT:
        raise ValueError(
            f"Expected {SC_BUTTON_COUNT} neural network outputs matching "
            f"ControllerButton (0..{SC_BUTTON_COUNT - 1}), got {length}."
        )

    mapped = []
    for raw_value in outputs:
        if isinstance(raw_value, bool):
            mapped.append(1 if raw_value else 0)
        elif isinstance(raw_value, int):
            mapped.append(1 if raw_value != 0 else 0)
        else:
            # Handles Python float as well as numpy floating scalars cleanly.
            mapped.append(1 if float(raw_value) >= threshold else 0)
    return tuple(mapped)
