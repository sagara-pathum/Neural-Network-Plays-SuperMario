"""Public facade for sending NES controller inputs to the SMBC game engine.

Hides POSIX shared memory, named semaphores, binary packing, and output-to-button
normalization behind the clean ``Controller`` interface.
"""

from __future__ import annotations

from typing import Optional

from .api.shared_controls import (
    SC_DEFAULT_SEM_FREE_NAME,
    SC_DEFAULT_SEM_READY_NAME,
    SC_DEFAULT_SHM_NAME,
    ScHeader,
    SharedControlsMemory,
)
from .module.button_mapper import (
    ButtonInput,
    ControllerButton,
    empty_button_states,
    map_outputs_to_buttons,
)


class Controller:
    """High-level controller interface writing to the game's shared controls IPC."""

    def __init__(
        self,
        shm_name: str = SC_DEFAULT_SHM_NAME,
        sem_free_name: str = SC_DEFAULT_SEM_FREE_NAME,
        sem_ready_name: str = SC_DEFAULT_SEM_READY_NAME,
        threshold: float = 0.5,
        default_timeout_ms: Optional[int] = 0,
    ) -> None:
        """
        Configure the controller client without connecting to shared memory yet.

        Args:
            shm_name (str): POSIX shared memory name (default ``"/smbc_controls"``).
            sem_free_name (str): Free-slot semaphore name (default ``"/smbc_ctrl_free"``).
            sem_ready_name (str): Ready semaphore name (default ``"/smbc_ctrl_ready"``).
            threshold (float): Default activation threshold for float network
                predictions passed to ``update()`` (default ``0.5``).
            default_timeout_ms (Optional[int]): Default semaphore wait timeout in
                milliseconds (``0`` = non-blocking, ``None`` = blocking lockstep).

        Returns:
            None.

        Raises:
            ValueError: If any IPC name is invalid or semaphore names collide.
            SharedControlsError: If POSIX IPC symbols cannot be resolved.

        Side Effects:
            Resolves POSIX IPC symbols inside ``SharedControlsMemory``.

        Used By:
            ``AI/main.py`` and standalone control scripts:
            Provides a clean entry point independent of ``Renderer``.
        """
        self.shm_name = shm_name
        self.sem_free_name = sem_free_name
        self.sem_ready_name = sem_ready_name
        self.threshold = threshold
        self.default_timeout_ms = default_timeout_ms
        self._memory = SharedControlsMemory(
            shm_name=shm_name,
            sem_free_name=sem_free_name,
            sem_ready_name=sem_ready_name,
        )

    @property
    def is_connected(self) -> bool:
        """
        Report whether the controller is attached to shared memory and semaphores.

        Args:
            None.

        Returns:
            bool: ``True`` when connected to ``/smbc_controls``; ``False`` otherwise.

        Raises:
            None.

        Side Effects:
            None.

        Used By:
            ``AI/main.py``:
            Checks connection status before attempting to send inputs.
        """
        return self._memory.is_open

    def __enter__(self) -> "Controller":
        """
        Enter context manager and connect to the game's shared controls segment.

        Args:
            None.

        Returns:
            Controller: Connected controller instance.

        Raises:
            FileNotFoundError: If the C++ game process has not created IPC yet.
            SharedControlsError: If mapping or header validation fails.

        Side Effects:
            Calls ``connect()`` to attach shared memory and semaphores.

        Used By:
            ``with Controller() as controller:`` blocks.
        """
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """
        Exit context manager and release local controller IPC handles.

        Args:
            exc_type (Any): Exception class, if an exception occurred.
            exc (Any): Exception instance, if any.
            tb (Any): Traceback object, if any.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Calls ``close()`` without unlinking IPC objects owned by C++.

        Used By:
            ``with Controller() as controller:`` blocks.
        """
        self.close()

    def connect(self) -> ScHeader:
        """
        Attach to the C++ game engine's shared controls segment and semaphores.

        Args:
            None.

        Returns:
            ScHeader: Validated 24-byte header from ``/smbc_controls``.

        Raises:
            FileNotFoundError: If the game engine has not created IPC objects yet.
            SharedControlsError: If header validation, ``mmap``, or ``sem_open`` fails.

        Side Effects:
            Maps ``/smbc_controls`` read/write and opens both named semaphores.

        Used By:
            ``AI/main.py`` and ``Controller.__enter__()``:
            Establishes IPC communication before sending button updates.
        """
        return self._memory.open()

    def update(
        self,
        button_states: ButtonInput,
        timeout_ms: Optional[int] = None,
        use_default_timeout: bool = True,
    ) -> Optional[int]:
        """
        Map button inputs or network predictions and write them to shared memory.

        Args:
            button_states (ButtonInput): An 8-element sequence (bools, ints, or
                floats), a mapping keyed by ``ControllerButton`` / name / index,
                or an 8-bit integer bitmask (``0..255``).
            timeout_ms (Optional[int]): Optional override for semaphore wait timeout
                in milliseconds (``0`` = non-blocking, ``None`` = blocking).
            use_default_timeout (bool): When ``True`` and ``timeout_ms`` is ``None``,
                use ``self.default_timeout_ms`` instead of blocking indefinitely.

        Returns:
            Optional[int]: New monotonic ``seq`` number written to shared memory,
            or ``None`` if the game loop had not consumed the prior input in time.

        Raises:
            SharedControlsError: If not connected or a semaphore operation fails.
            ValueError: If ``button_states`` contains invalid keys, counts, or values.
            TypeError: If ``button_states`` is an unsupported type.

        Side Effects:
            Writes 8 normalized bytes and increments ``seq`` in ``/smbc_controls``,
            then signals ``/smbc_ctrl_ready``.

        Used By:
            ``AI/main.py``:
            Primary API for sending each neural network action to Mario.
        """
        mapped = map_outputs_to_buttons(button_states, threshold=self.threshold)
        effective_timeout = (
            self.default_timeout_ms
            if (timeout_ms is None and use_default_timeout)
            else timeout_ms
        )
        return self._memory.write_state(mapped, timeout_ms=effective_timeout)

    def release_all(self, timeout_ms: Optional[int] = None) -> Optional[int]:
        """
        Send an all-released neutral button state (all 8 buttons set to 0).

        Args:
            timeout_ms (Optional[int]): Optional semaphore wait timeout in ms.

        Returns:
            Optional[int]: New ``seq`` value written, or ``None`` if timed out.

        Raises:
            SharedControlsError: If not connected or a semaphore operation fails.

        Side Effects:
            Clears all remote button states in shared memory so Mario does not
            keep running or jumping after shutdown or pause.

        Used By:
            ``AI/main.py`` during shutdown before closing controller handles.
        """
        if not self.is_connected:
            return None
        return self.update(empty_button_states(), timeout_ms=timeout_ms)

    def close(self) -> None:
        """
        Release local shared memory and semaphore handles without unlinking them.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        Side Effects:
            Unmaps ``/smbc_controls`` and closes process-local IPC descriptors.
            Does not call ``shm_unlink()`` or ``sem_unlink()``.

        Used By:
            ``AI/main.py`` and ``Controller.__exit__()``:
            Ensures clean resource teardown on shutdown.
        """
        self._memory.close()


__all__ = ["Controller", "ControllerButton"]
