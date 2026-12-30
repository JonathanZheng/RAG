"""Register variants by config path. Registration never constructs a component."""

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Variant:
    """Require paths for mandatory slots and slot:capability for specific providers."""

    implementation: type
    parameters: dict[str, type] = field(default_factory=dict)
    required_params: frozenset[str] = frozenset()
    provides: frozenset[str] = frozenset()
    requires: frozenset[str] = frozenset()
    excludes: frozenset[str] = frozenset()
    validate: Callable[[dict], None] | None = None
    similarities: frozenset[str] = frozenset()


class Registry:
    def __init__(self):
        self._variants: dict[tuple[str, str], Variant] = {}

    def register(self, path: str, name: str, variant: Variant):
        for key, expected in variant.parameters.items():
            if not isinstance(expected, type):
                raise TypeError(f"{path}.{key} must declare a plain class")
        if (path, name) in self._variants:
            raise ValueError(f"Duplicate {path}: {name}")
        self._variants[path, name] = variant

    def lookup(self, path: str, name: str) -> Variant:
        if not isinstance(name, str) or (path, name) not in self._variants:
            raise ValueError(f"Unknown {path}.name: {name}")
        return self._variants[path, name]
