"""Kernel backends."""

from .base import KernelBackend
from .numpy_backend import NumpyBackend

__all__ = ["KernelBackend", "NumpyBackend", "get_backend", "list_backends", "register_backend"]

_backends: dict[str, KernelBackend] = {"numpy": NumpyBackend()}


def get_backend(name: str = "numpy") -> KernelBackend:
    try:
        return _backends[name]
    except KeyError:
        raise ValueError(f"Unknown backend: {name!r}") from None


def register_backend(name: str, backend: KernelBackend) -> None:
    _backends[name] = backend


def list_backends() -> list[str]:
    return sorted(_backends)
