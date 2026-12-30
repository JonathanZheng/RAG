from importlib import import_module


def test_subpackages_import():
    for name in (
        "core",
        "ingest",
        "index",
        "retrieve",
        "generate",
        "judge",
        "guard",
        "pipelines",
        "eval",
        "ops",
    ):
        import_module(f"ragkit.{name}")
