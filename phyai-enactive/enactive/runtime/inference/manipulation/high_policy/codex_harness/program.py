"""Bounded Python expressions and control flow over the existing planner tools.

This evaluates data only; it never imports Python objects or executes source with
eval/exec. A physical tool call ends the program before the environment moves.
"""

from __future__ import annotations

import ast
import json
import math
import operator
from typing import Any, Callable


_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
_FUNCTIONS = {"abs": abs, "min": min, "max": max, "sum": sum, "len": len, "round": round}


def run_program(
    code: str, *, observation: dict[str, Any],
    call_tool: Callable[[str, dict[str, Any]], Any],
    check_cancelled: Callable[[], None],
) -> None:
    """Run one decision program; the caller's terminal tool stops evaluation."""
    if not isinstance(code, str) or len(code) > 16000:
        raise ValueError("Program must be a string of at most 16000 characters")
    tree = ast.parse(code)
    values: dict[str, Any] = {"observation": observation}
    remaining = 1024

    def bounded(value):
        # Bound data before it can be reused in another expression.
        encoded = json.dumps(value, allow_nan=False)
        if len(encoded) > 65536:
            raise ValueError("Program value exceeds 64 KiB")
        return value

    def evaluate(node):
        nonlocal remaining
        check_cancelled()
        remaining -= 1
        if remaining < 0:
            raise ValueError("Program exceeded its 1024-node execution budget")
        if isinstance(node, ast.Constant):
            return bounded(node.value)
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return bounded([evaluate(item) for item in node.elts])
        if isinstance(node, ast.Dict):
            return bounded({evaluate(key): evaluate(value) for key, value in zip(node.keys, node.values)})
        if isinstance(node, ast.Subscript):
            return evaluate(node.value)[evaluate(node.slice)]
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            left, right = evaluate(node.left), evaluate(node.right)
            if not all(isinstance(item, (int, float)) and math.isfinite(item)
                       and abs(item) <= 1e12 for item in (left, right)):
                raise ValueError("Arithmetic requires finite numbers with magnitude at most 1e12")
            return bounded(_ARITHMETIC[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(value, (int, float)):
                return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BoolOp):
            result = evaluate(node.values[0])
            for item in node.values[1:]:
                if (isinstance(node.op, ast.And) and not result
                        or isinstance(node.op, ast.Or) and result):
                    break
                result = evaluate(item)
            return result
        if isinstance(node, ast.Compare):
            left = evaluate(node.left)
            for op, item in zip(node.ops, node.comparators):
                right = evaluate(item)
                if type(op) not in _COMPARE:
                    raise ValueError(f"Unsupported program comparison: {type(op).__name__}")
                if not _COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return evaluate(node.body if evaluate(node.test) else node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            keywords = [item.arg for item in node.keywords]
            if None in keywords or len(set(keywords)) != len(keywords):
                raise ValueError("Program calls require unique named arguments without unpacking")
            args = [evaluate(item) for item in node.args]
            kwargs = {item.arg: evaluate(item.value) for item in node.keywords}
            if name in _FUNCTIONS:
                return bounded(_FUNCTIONS[name](*args, **kwargs))
            if args:
                raise ValueError("Planner tools require named arguments")
            return bounded(call_tool(name, kwargs))
        raise ValueError(f"Unsupported program expression: {type(node).__name__}")

    def statements(body):
        for node in body:
            check_cancelled()
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "observation":
                    raise ValueError("observation is read-only")
                values[node.targets[0].id] = evaluate(node.value)
            elif isinstance(node, ast.Expr):
                evaluate(node.value)
            elif isinstance(node, ast.If):
                statements(node.body if evaluate(node.test) else node.orelse)
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and not node.orelse:
                if node.target.id == "observation":
                    raise ValueError("observation is read-only")
                items = evaluate(node.iter)
                if not isinstance(items, (list, dict)) or len(items) > 256:
                    raise ValueError("Program for loops require a list or dict of at most 256 items")
                for item in items:
                    values[node.target.id] = item
                    statements(node.body)
            else:
                raise ValueError(f"Unsupported program statement: {type(node).__name__}")

    statements(tree.body)
    raise ValueError("Program must end by selecting one available action or finish tool")


class ProgramDecision(Exception):
    """Return a tool selection without executing its physical action."""

    def __init__(self, name: str, arguments: dict[str, Any]):
        self.call = {"name": name, "arguments": arguments}
        super().__init__(name)
