"""Low-level POSIX shared memory IPC helpers for the controller package."""

from .shared_controls import (
    SC_BUTTON_COUNT,
    SC_DEFAULT_SEM_FREE_NAME,
    SC_DEFAULT_SEM_READY_NAME,
    SC_DEFAULT_SHM_NAME,
    SC_HEADER_FORMAT,
    SC_HEADER_SIZE,
    SC_LAYOUT_FORMAT,
    SC_MAGIC,
    SC_NAME_MAX,
    SC_STATE_SIZE,
    SC_TOTAL_SIZE,
    SC_VERSION,
    ScHeader,
    SharedControlsError,
    SharedControlsMemory,
    validate_ipc_name,
)

__all__ = [
    "SC_BUTTON_COUNT",
    "SC_STATE_SIZE",
    "SC_MAGIC",
    "SC_VERSION",
    "SC_HEADER_FORMAT",
    "SC_HEADER_SIZE",
    "SC_LAYOUT_FORMAT",
    "SC_TOTAL_SIZE",
    "SC_NAME_MAX",
    "SC_DEFAULT_SHM_NAME",
    "SC_DEFAULT_SEM_FREE_NAME",
    "SC_DEFAULT_SEM_READY_NAME",
    "ScHeader",
    "SharedControlsError",
    "SharedControlsMemory",
    "validate_ipc_name",
]
