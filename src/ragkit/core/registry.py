"""Register variants by config path. Registration never constructs a component."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Variant:
    implementation: type
    parameters: dict[str, type] = field(default_factory=dict)
    required_params: frozenset[str] = frozenset()
    provides: frozenset[str] = frozenset()
    requires: frozenset[str] = frozenset()
    excludes: frozenset[str] = frozenset()
    similarities: frozenset[str] = frozenset()


class Registry:
    def __init__(self):
        self._variants: dict[tuple[str, str], Variant] = {}

    def register(self, path: str, name: str, variant: Variant):
        if (path, name) in self._variants:
            raise ValueError(f"Duplicate {path}: {name}")
        self._variants[path, name] = variant

    def lookup(self, path: str, name: str) -> Variant:
        if not isinstance(name, str) or (path, name) not in self._variants:
            raise ValueError(f"Unknown {path}.name: {name}")
        return self._variants[path, name]
