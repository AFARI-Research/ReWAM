"""Decoder registry for stage 1 models."""

from typing import Callable, Dict, Optional, Type, Union

DECODERS: Dict[str, Type] = {}
__all__ = ["DECODERS", "register_decoder"]


def _add_to_registry(name: str, cls: Type) -> Type:
    if name in DECODERS and DECODERS[name] is not cls:
        raise ValueError(f"Decoder '{name}' is already registered.")
    DECODERS[name] = cls
    return cls


def register_decoder(cls: Optional[Type] = None, *, name: Optional[str] = None) -> Union[Callable[[Type], Type], Type]:
    """Register an decoder class in ``DECODERS``.

    Can be used either as ``@register_decoder()`` (optionally passing ``name``) or
    via ``register_decoder(MyClass)`` after the class definition.
    """

    def decorator(inner_cls: Type) -> Type:
        decoder_name = name or inner_cls.__name__
        return _add_to_registry(decoder_name, inner_cls)

    if cls is None:
        return decorator

    return decorator(cls)


# Import modules that perform registration on import.
from .image_decoder import ImageDecoder
from .temporal_untubelet_decoder import TemporalUntubeletDecoder
