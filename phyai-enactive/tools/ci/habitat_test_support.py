from __future__ import annotations

import ast
from pathlib import Path


HABITAT_EVALUATOR = (
    Path(__file__).resolve().parents[2] / "benchmarks/Habitat-Navigation-Benchmark/internnav/evaluator"
)
HABITAT_HTTP_CLIENT = HABITAT_EVALUATOR / "HTTPTrajectoryClient.py"


def habitat_client_method(tree: ast.Module, name: str) -> ast.FunctionDef:
    methods = [
        member
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for member in node.body
        if isinstance(member, ast.FunctionDef) and member.name == name
    ]
    assert len(methods) == 1, f"{HABITAT_HTTP_CLIENT}: expected one {name} method, found {len(methods)}"
    return methods[0]
