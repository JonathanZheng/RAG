"""Resolve YAML inheritance, then validate all selections before construction."""

from pathlib import Path

import yaml

from .registry import Registry

# A singleton component is a map with a name. Lists preserve execution order.
_SINGLE = {
    "dataset",
    "model",
    "ingest.chunker",
    "index.store",
    "index.embedder",
    "retrieve.retriever",
    "retrieve.fusion",
    "generate",
    "generate.context_format",
    "pipeline",
    "eval.judge",
}
_MANY = {
    "ingest.cleaners",
    "ingest.enrichers",
    "retrieve.transforms",
    "retrieve.postprocessors",
    "guards",
    "eval.metrics",
}
_VALUES = {
    "seed": int,
    "index.similarity": str,
    "retrieve.context_tokens": int,
    "eval.repeats": int,
}
_GROUPS = {"ingest", "index", "retrieve", "eval"}


class ConfigError(ValueError):
    """A run configuration could not be read or validated."""


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ConfigError(
                f"Duplicate YAML key in mapping at line {node.start_mark.line + 1}"
            )
        return result


def _merge(base, changes, prefix=""):
    result = base.copy() if isinstance(base, dict) else {}
    if "name" in changes and changes["name"] != result.get("name"):
        result.clear()
    for key, value in changes.items():
        if not isinstance(key, str) or "." in key:
            raise ValueError(f"Unknown key {key}")
        if value is None and (not prefix or prefix[:-1] in _GROUPS):
            slot = prefix + key
            if slot not in _GROUPS | _SINGLE | _MANY | _VALUES.keys():
                raise ValueError(f"Unknown {slot}")
            result.pop(key, None)
        elif isinstance(value, dict):
            result[key] = _merge(result.get(key, {}), value, prefix + key + ".")
        else:
            result[key] = value
    return result


def _read(path, seen):
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular extends: {path.name}")
    with path.open(encoding="utf8") as stream:
        changes = yaml.load(stream, Loader=_Loader)
    if not isinstance(changes, dict):
        raise TypeError(f"Expected a map in {path.name}")
    base = {}
    if "extends" in changes:
        parent = changes.pop("extends")
        if not isinstance(parent, str):
            raise ValueError("extends must be a path")
        base = _read(path.parent / parent, seen | {path})
    return _merge(base, changes)


def _check_type(path, value, expected):
    if expected is float and type(value) is int:
        return
    if not isinstance(value, expected) or (
        isinstance(value, bool) and expected is not bool
    ):
        raise ValueError(f"{path} must be {expected.__name__}")


def _settings(path, block):
    if path in {"model", "eval.judge"}:
        thinking = block.get("thinking", True)
        if thinking and "temperature" in block:
            raise ValueError(f"{path}.temperature conflicts with thinking")
        if not 0 <= block.get("temperature", 0) <= 2:
            raise ValueError(f"{path}.temperature must be between 0 and 2")
        if "effort" in block and (
            not thinking or block["effort"] not in ("low", "high", "max")
        ):
            raise ValueError(f"{path}.effort needs thinking and low, high or max")
    for key in ("max_steps", "max_tokens", "k", "n"):
        if key in block and block[key] <= 0:
            raise ValueError(f"{path}.{key} must be positive")


def load_config(path: Path, registry: Registry) -> dict:
    """Recipes declare mandatory settings (including seed) through requires."""
    try:
        return _validate(_read(Path(path), set()), registry)
    except (OSError, yaml.YAMLError, ValueError, TypeError) as exc:
        raise ConfigError(str(exc)) from exc


def _validate(config, registry):
    selected = {}
    capabilities = set()
    present = set()

    def select(slot, label, block):
        _check_type(label, block, dict)
        name = block.get("name")
        variant = registry.lookup(slot, name)
        selected[f"{label}={name}"] = variant
        present.add(slot)
        capabilities.update(f"{slot}:{cap}" for cap in variant.provides)
        if not slot.startswith("eval."):
            capabilities.update(variant.provides)
        # Resolve parameter nulls only after checking the selected schema.
        for key in variant.parameters.keys() & block.keys():
            if block[key] is None:
                del block[key]
        if slot == "generate" and block.get("context_format") is None:
            block.pop("context_format", None)
        for key in variant.required_params:
            if block.get(key) is None:
                raise ValueError(f"{label}={name} requires {label}.{key}")
        for key, value in block.items():
            if key == "name":
                continue
            child = f"{slot}.{key}"
            if child == "generate.context_format":
                select(child, child, value)
            elif key in variant.parameters:
                _check_type(f"{label}.{key}", value, variant.parameters[key])
            else:
                raise ValueError(f"Unknown {label}.{key} for {name}")
        _settings(slot, block)
        if variant.validate:
            variant.validate(block)

    def visit(group, prefix=""):
        _check_type(prefix or "config", group, dict)
        for key, value in group.items():
            slot = prefix + str(key)
            present.add(slot)
            if slot in _GROUPS:
                visit(value, slot + ".")
            elif slot in _VALUES:
                _check_type(slot, value, _VALUES[slot])
                if slot in {"eval.repeats", "retrieve.context_tokens"} and value <= 0:
                    raise ValueError(f"{slot} must be positive")
            elif slot in _SINGLE:
                select(slot, slot, value)
            elif slot in _MANY:
                _check_type(slot, value, list)
                for i, item in enumerate(value):
                    select(slot, f"{slot}[{i}]", item)
            else:
                raise ValueError(f"Unknown {slot}")

    visit(config)
    transforms = config.get("retrieve", {}).get("transforms", [])
    if any(b["name"] == "hyde" for b in transforms[:-1]):
        raise ValueError("hyde must be last")
    processors = config.get("retrieve", {}).get("postprocessors", [])
    if any(b["name"] == "compression" for b in processors[:-1]):
        raise ValueError("compression must be last")
    if "pipeline" not in config:
        raise ValueError("Missing pipeline")
    similarity = config.get("index", {}).get("similarity")
    if similarity is not None:
        select("index.similarity", "index.similarity", {"name": similarity})
    if config.get("model", {}).get("temperature", 0) > 0:
        capabilities.add("positive_temperature")
    for label, variant in selected.items():
        for conflict in variant.excludes & present:
            raise ValueError(f"{label} conflicts with {conflict}")
        for missing in variant.requires - capabilities - present:
            provider = missing.partition(":")[0]
            conflict = next(
                (key for key in selected if key.startswith(provider + "=")), None
            )
            detail = f", selected {conflict}" if conflict else ""
            raise ValueError(f"{label} requires {missing}{detail}")
        if variant.similarities and similarity not in variant.similarities:
            raise ValueError(f"{label} conflicts with index.similarity={similarity}")
    return config
