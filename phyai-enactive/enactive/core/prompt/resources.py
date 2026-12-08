"""Portable Python recipes with checkpoint-local sibling imports."""

from __future__ import annotations

import ast
import base64
import builtins
import hashlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any


_RECIPE_PACKAGE = "scripts.configs.prompts"
_SHIPPED_PROMPTS = Path(__file__).resolve().parents[3] / "scripts/configs/prompts"
PROMPT_RESOURCE_FILENAME = "prompt_resource.json"
PROMPT_RESOURCE_VERSION = 1


def _sibling_module(module: str, level: int) -> str | None:
    if level == 1 and module.isidentifier():
        return module
    if level == 0 and module.startswith(_RECIPE_PACKAGE + "."):
        name = module.removeprefix(_RECIPE_PACKAGE + ".")
        if name.isidentifier():
            return name
    return None


def read_prompt_sources(entry: Path) -> dict[str, bytes]:
    """Collect static recipe imports, including transitive sibling recipes."""
    bundled = read_bundled_prompt_sources(entry)
    if bundled is not None:
        return bundled
    sources: dict[str, bytes] = {}

    def collect(path: Path) -> None:
        if path.stem in sources:
            return
        source = path.read_bytes()
        sources[path.stem] = source
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.Import) and any(
                alias.name == _RECIPE_PACKAGE or alias.name.startswith(_RECIPE_PACKAGE + ".")
                for alias in node.names
            ):
                raise ValueError(f"{path}: import recipe siblings with 'from <module> import <name>'")
            if not isinstance(node, ast.ImportFrom):
                continue
            if (node.level == 0 and node.module == _RECIPE_PACKAGE) or (node.level == 1 and node.module is None):
                names = [alias.name for alias in node.names]
            else:
                sibling = _sibling_module(node.module or "", node.level)
                if sibling is None:
                    continue
                names = [sibling]
            for name in names:
                sibling_path = path.with_name(name + ".py")
                if not sibling_path.is_file() and node.level == 0:
                    sibling_path = _SHIPPED_PROMPTS / sibling_path.name
                if not sibling_path.is_file():
                    raise FileNotFoundError(f"Prompt recipe {path} depends on missing sibling {name!r}")
                collect(sibling_path)

    collect(entry)
    return sources


def execute_prompt_sources(namespace: dict[str, Any], entry: str, sources: dict[str, bytes]) -> None:
    """Evaluate a recipe with imports scoped to its own source bundle."""
    entry_path = Path(namespace["__file__"])
    modules: dict[str, ModuleType] = {}

    def load_sibling(name: str) -> ModuleType:
        if name not in sources:
            raise ImportError(f"Prompt recipe {entry_path} has no bundled sibling {name!r}")
        if name not in modules:
            module = ModuleType(f"{namespace['__name__']}.{name}")
            module.__file__ = str(entry_path.with_name(name + ".py"))
            modules[name] = module
            execute(module.__dict__, name)
        return modules[name]

    def import_recipe(name, globals=None, locals=None, fromlist=(), level=0):
        sibling = _sibling_module(name, level)
        if sibling is not None and fromlist:
            return load_sibling(sibling)
        if (level == 0 and name == _RECIPE_PACKAGE) or (level == 1 and not name):
            package = ModuleType(_RECIPE_PACKAGE)
            for item in fromlist:
                setattr(package, item, load_sibling(item))
            return package
        return builtins.__import__(name, globals, locals, fromlist, level)

    def execute(target: dict[str, Any], name: str) -> None:
        target["__builtins__"] = dict(vars(builtins), __import__=import_recipe)
        exec(compile(sources[name], target["__file__"], "exec", dont_inherit=True), target)

    execute(namespace, entry)


def prompt_source_digest(sources: dict[str, bytes]) -> str:
    digests = {name: hashlib.sha256(content).hexdigest() for name, content in sources.items()}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode("utf-8")).hexdigest()


def prompt_resource_payload(entry: Path, sources: dict[str, bytes]) -> dict[str, Any]:
    return {
        "version": PROMPT_RESOURCE_VERSION,
        "entry": entry.name,
        "sha256": prompt_source_digest(sources),
        "siblings": {
            name: base64.b64encode(content).decode("ascii")
            for name, content in sorted(sources.items()) if name != entry.stem
        },
    }


def read_bundled_prompt_sources(entry: Path, *, required: bool = False) -> dict[str, bytes] | None:
    marker = entry.parent / PROMPT_RESOURCE_FILENAME
    if not required and not (marker.exists() or marker.is_symlink()):
        return None
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint prompt resource: {marker}")
    if payload.get("entry") != entry.name:
        if required:
            raise ValueError(f"Checkpoint prompt resource entry disagrees with model.config.prompt_path: {marker}")
        return None
    if type(payload.get("version")) is not int or payload["version"] != PROMPT_RESOURCE_VERSION:
        raise ValueError(f"Unsupported checkpoint prompt resource version in {marker}")
    if marker.is_symlink() or entry.is_symlink():
        raise ValueError(f"Checkpoint prompt resource must be stored alongside its entry: {marker}")
    siblings = payload.get("siblings")
    if not isinstance(siblings, dict) or entry.stem in siblings:
        raise ValueError(f"Invalid checkpoint prompt siblings in {marker}")
    sources = {entry.stem: entry.read_bytes()}
    for name, content in siblings.items():
        if not name.isidentifier() or not isinstance(content, str):
            raise ValueError(f"Invalid checkpoint prompt sibling {name!r} in {marker}")
        sources[name] = base64.b64decode(content, validate=True)
    if prompt_source_digest(sources) != payload.get("sha256"):
        raise ValueError(f"Checkpoint prompt resource digest does not match {marker}")
    return sources
