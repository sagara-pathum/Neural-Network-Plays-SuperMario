"""Public exports for the SuperMarioBros-C AI application package.

Uses lazy attribute resolution (PEP 562) so importing ``AI.controller`` does
not pull in ``renderer`` or ``numpy``, importing ``AI.keyboard`` does not pull
in ``renderer``, ``numpy``, or ``pygame``, and importing ``AI.renderer`` does
not pull in ``controller``, ``keyboard``, or ``pygame``.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .controller import Controller, ControllerButton
    from .keyboard import Keyboard
    from .renderer import Renderer

__all__ = ["Renderer", "Controller", "ControllerButton", "Keyboard"]


def __getattr__(name: str) -> Any:
    """
    Lazily resolve top-level package exports on first access.

    Args:
        name (str): Attribute name requested from the ``AI`` package.

    Returns:
        Any: Exported ``Renderer``, ``Controller``, or ``ControllerButton`` class.

    Raises:
        AttributeError: If ``name`` is not a public export of ``AI``.

    Side Effects:
        Imports only the subpackage required for the requested symbol.

    Used By:
        Callers running ``from AI import Renderer`` or ``from AI import Controller``.
    """
    if name == "Renderer":
        from .renderer import Renderer
        return Renderer
    if name == "Controller":
        from .controller import Controller
        return Controller
    if name == "ControllerButton":
        from .controller import ControllerButton
        return ControllerButton
    if name == "Keyboard":
        from .keyboard import Keyboard
        return Keyboard
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
