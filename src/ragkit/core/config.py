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


def _merge(base, changes, prefix=""):
    result = base.copy() if isinstance(base, dict) else {}
    if "name" in changes and changes["name"] != result.get("name"):
        result.clear()
    for key, value in changes.items():
        if not isinstance(key, str) or "." in key:
            raise ValueError(f"Unknown key {key}")
        if value is None:
            slot = prefix + key
            if (
                key not in result
                and slot not in _GROUPS | _SINGLE | _MANY | _VALUES.keys()
            ):
                if not (prefix == "" or prefix[:-1] in _GROUPS):
                    # Validate an explicit null against the selected parameter schema.
                    result[key] = None
                    continue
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
        changes = yaml.safe_load(stream)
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
        thinking = block.get("thinking", False)
        if thinking and "temperature" in block:
            raise ValueError(f"{path}.temperature conflicts with thinking")
        if "effort" in block and (
            not thinking or block["effort"] not in ("low", "high", "max")
        ):
            raise ValueError(f"{path}.effort needs thinking and low, high or max")
    if path == "pipeline" and "max_steps" in block and block["max_steps"] <= 0:
        raise ValueError("pipeline.max_steps must be positive")


def load_config(path: Path, registry: Registry) -> dict:
    config = _read(Path(path), set())
    selected = {}
    capabilities = set()
    present = set()

    def select(slot, label, block):
        _check_type(label, block, dict)
        name = block.get("name")
        variant = registry.lookup(slot, name)
        selected[f"{label}={name}"] = variant
        capabilities.update(variant.provides)
        for key in variant.required_params - block.keys():
            raise ValueError(f"{label}={name} requires {label}.{key}")
        for key, value in list(block.items()):
            if value is None and key in variant.parameters:
                del block[key]
                if key in variant.required_params:
                    raise ValueError(f"{label}={name} requires {label}.{key}")
                continue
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

    def visit(group, prefix=""):
        _check_type(prefix or "config", group, dict)
        for key, value in group.items():
            slot = prefix + str(key)
            present.add(slot)
            if slot in _GROUPS:
                visit(value, slot + ".")
            elif slot in _VALUES:
                _check_type(slot, value, _VALUES[slot])
            elif slot in _SINGLE:
                select(slot, slot, value)
            elif slot in _MANY:
                _check_type(slot, value, list)
                for i, item in enumerate(value):
                    select(slot, f"{slot}[{i}]", item)
            else:
                raise ValueError(f"Unknown {slot}")

    visit(config)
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
            raise ValueError(
                f"{label} requires {missing}, selected {', '.join(selected)}"
            )
        if variant.similarities and similarity not in variant.similarities:
            raise ValueError(f"{label} conflicts with index.similarity={similarity}")
    return config
