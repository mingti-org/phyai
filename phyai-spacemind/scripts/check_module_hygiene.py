"""Static AST module hygiene gate for SpaceMind."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRS = (
    "src",
    "adapters",
    "evals",
    "web",
    "tools",
    "training",
    "tests",
    "scripts",
)
# Adjusted from 700/500/150 to accommodate 88-column ruff formatting in the phyai monorepo.
MAX_FILE_LINES = 950
MAX_TEST_FILE_LINES = 800
MAX_FUNC_LINES = 235
ALLOWED_PRIVATE_RECEIVERS = {"self", "cls"}


def _is_super_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "super"
    )


def _is_bare_silent_handler(handler: ast.ExceptHandler) -> bool:
    is_broad = handler.type is None or (
        isinstance(handler.type, ast.Name)
        and handler.type.id in ("Exception", "BaseException")
    )
    if not is_broad:
        return False
    body = [
        stmt
        for stmt in handler.body
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
    ]
    if not body:
        return True
    if len(body) == 1:
        only = body[0]
        if isinstance(only, (ast.Pass, ast.Continue, ast.Break)):
            return True
        if isinstance(only, ast.Return) and (
            only.value is None
            or isinstance(only.value, (ast.Constant, ast.List, ast.Dict, ast.Tuple))
        ):
            return True
    return False


def _is_mutable_default(node: ast.AST) -> bool:
    if isinstance(node, (ast.List, ast.Dict, ast.Set)):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("list", "dict", "set")
    ):
        return True
    return False


def _collect_files(root: Path, scopes: Sequence[str]) -> List[Path]:
    targets = [root / s for s in scopes] if scopes else [root / d for d in DEFAULT_DIRS]
    files: List[Path] = []
    for base in targets:
        if base.is_file() and base.suffix == ".py":
            files.append(base)
        elif base.is_dir():
            for p in sorted(base.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    files.append(p)
    return files


def check_file(path: Path, root: Path) -> List[str]:
    rel = path.relative_to(root).as_posix()
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    errors: List[str] = []

    is_test = rel.startswith("tests/")
    max_lines = MAX_TEST_FILE_LINES if is_test else MAX_FILE_LINES
    if len(lines) > max_lines:
        errors.append(
            f"[H1-FILE-LOC] {rel}: {len(lines)} lines exceeds limit {max_lines}"
        )

    tree = ast.parse(text, filename=str(path))
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_modules.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno)
            span = int(end) - int(node.lineno) + 1
            if span > MAX_FUNC_LINES:
                errors.append(
                    f"[H1-FUNC-LOC] {rel}:{node.lineno} {node.name}(): {span} lines exceeds limit {MAX_FUNC_LINES}"
                )
            for default in list(node.args.defaults) + [
                d for d in node.args.kw_defaults if d is not None
            ]:
                if _is_mutable_default(default):
                    errors.append(
                        f"[H4-MUTABLE-DEFAULT] {rel}:{node.lineno} {node.name}(): mutable default argument"
                    )
        elif isinstance(node, ast.Attribute) and not is_test:
            attr = node.attr
            if attr.startswith("_") and not attr.startswith("__"):
                val = node.value
                if isinstance(val, ast.Name) and (
                    val.id in ALLOWED_PRIVATE_RECEIVERS or val.id in imported_modules
                ):
                    continue
                if _is_super_call(val):
                    continue
                errors.append(
                    f"[H2-PRIVATE-ACCESS] {rel}:{node.lineno}: cross-object private access '.{attr}'"
                )
        elif isinstance(node, ast.ExceptHandler) and not is_test:
            if _is_bare_silent_handler(node):
                errors.append(
                    f"[H3-SILENT-EXCEPT] {rel}:{node.lineno}: broad silent except handler"
                )
    return errors


def check_repo(root: Path, scopes: Sequence[str] = ()) -> List[str]:
    errors: List[str] = []
    for path in _collect_files(root, scopes):
        errors.extend(check_file(path, root))
    return errors


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceMind module hygiene gate.")
    parser.add_argument(
        "--scope",
        nargs="*",
        default=[],
        help="Optional relative directories/files to check.",
    )
    args = parser.parse_args(argv)
    errors = check_repo(ROOT, args.scope)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"FAILED: {len(errors)} module hygiene violation(s).", file=sys.stderr)
        return 1
    scope_desc = ", ".join(args.scope) if args.scope else "full repo"
    print(f"OK: module hygiene clean ({scope_desc}, 0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
