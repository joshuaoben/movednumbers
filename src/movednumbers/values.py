"""Read numbers out of Python syntax without running any of it."""

from __future__ import annotations

import ast
import math
import re

_CONSTANTS = {
    "np.pi": math.pi, "numpy.pi": math.pi, "math.pi": math.pi,
    "np.e": math.e, "math.e": math.e,
    "np.inf": math.inf, "math.inf": math.inf, "numpy.inf": math.inf,
    "xp.pi": math.pi, "xp.e": math.e, "xp.inf": math.inf,
    "sys.float_info.epsilon": 2.220446049250313e-16,
}
_EPS = {
    "float": 2.220446049250313e-16, "np.float64": 2.220446049250313e-16,
    "np.double": 2.220446049250313e-16, "np.float32": 1.1920928955078125e-07,
    "np.single": 1.1920928955078125e-07, "np.float16": 0.0009765625,
}
_CASTS = {"float", "np.float64", "np.float32", "np.double", "numpy.float64", "int"}
WRAPPERS = {
    "array", "asarray", "approx", "Decimal", "Fraction", "float", "int", "complex",
    "float64", "float32", "int64", "int32", "Quantity", "matrix", "csr_matrix",
    "csc_matrix", "coo_matrix", "Angle", "tuple", "list", "set", "frozenset",
    "mpf", "mpc", "Series", "DataFrame",
}
_WRAPPER_METHODS = {"astype", "reshape", "ravel", "flatten", "copy", "to"}
_DECIMAL_IN_TEXT = re.compile(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+")
_MAX_CANDIDATES = 32


def dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def callee(node: ast.Call) -> str:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return dotted(node.func)


def src(node: ast.AST) -> str:
    return ast.unparse(node)


def fold(node: ast.AST, env=None, _depth: int = 0):
    """Return the set of numbers an expression can stand for, or None.

    A conditional expression gives both branches. ``env(name)`` returns the list
    of expressions bound to a name.
    """
    if _depth > 12:
        return None
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):
            return (node.value,)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = fold(node.operand, env, _depth + 1)
        if inner is None:
            return None
        return tuple(-v for v in inner) if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp):
        left = fold(node.left, env, _depth + 1)
        right = fold(node.right, env, _depth + 1)
        if left is None or right is None or len(left) * len(right) > _MAX_CANDIDATES:
            return None
        results = []
        for a in left:
            for b in right:
                value = _apply(node.op, a, b)
                if value is None:
                    return None
                results.append(value)
        return tuple(results)
    if isinstance(node, ast.IfExp):
        body = fold(node.body, env, _depth + 1)
        other = fold(node.orelse, env, _depth + 1)
        if body is None or other is None:
            return None
        return body + other
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = dotted(node)
        if name in _CONSTANTS:
            return (_CONSTANTS[name],)
        if isinstance(node, ast.Attribute) and node.attr in ("eps", "epsilon"):
            call = node.value
            if isinstance(call, ast.Call) and callee(call) == "finfo" and len(call.args) == 1:
                value = _EPS.get(dotted(call.args[0]))
                return None if value is None else (value,)
        if env is not None and isinstance(node, ast.Name):
            bound = env(node.id)
            if bound:
                results = []
                for expr in bound:
                    value = fold(expr, env, _depth + 1)
                    if value is None:
                        return None
                    results.extend(value)
                return tuple(results[:_MAX_CANDIDATES])
        return None
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        name = dotted(node.func)
        if name in _CASTS:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                try:
                    return (float(arg.value),)
                except ValueError:
                    return None
            return fold(arg, env, _depth + 1)
    return None


def _apply(op: ast.operator, a, b):
    try:
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.FloorDiv):
            return a // b
        if isinstance(op, ast.Pow):
            if abs(b) > 400 or abs(a) > 1e100:
                return None
            value = a ** b
            return None if isinstance(value, complex) else value
    except (ArithmeticError, ValueError, TypeError):
        return None
    return None


def is_literal(node: ast.AST) -> bool:
    """Whether an expression is written-out data, as an expected answer is."""
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float, complex):
            return True
        return isinstance(node.value, str) and bool(_DECIMAL_IN_TEXT.search(node.value))
    if isinstance(node, ast.UnaryOp):
        return is_literal(node.operand)
    if isinstance(node, ast.BinOp):
        left, right = is_literal(node.left), is_literal(node.right)
        if left and right:
            return True
        # One written-out side and a unit or constant, as in ``5 * u.m``. A plain
        # variable, as in ``peaks - 1``, makes the result computed.
        if left:
            return isinstance(node.right, ast.Attribute)
        return right and isinstance(node.left, ast.Attribute)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return bool(node.elts) and all(_is_element(e) for e in node.elts) and bool(numbers(node))
    if isinstance(node, ast.Dict):
        return bool(node.values) and all(_is_element(v) for v in node.values) and bool(numbers(node))
    if isinstance(node, ast.Call):
        name = callee(node)
        if name in _WRAPPER_METHODS and isinstance(node.func, ast.Attribute):
            return is_literal(node.func.value)
        if name in WRAPPERS:
            return bool(node.args) and is_literal(node.args[0])
        return False
    if isinstance(node, ast.Attribute) and node.attr == "T":
        return is_literal(node.value)
    return False


def _is_element(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if dotted(node):
        return True
    return is_literal(node)


def numbers(node: ast.AST, env=None) -> list:
    """The numbers written in an expected-value expression, in reading order."""
    found: list = []
    _collect(node, env, found)
    return found


def _collect(node, env, found, depth=0) -> None:
    if node is None or depth > 40:
        return
    if isinstance(node, (ast.Constant, ast.UnaryOp, ast.BinOp, ast.Name, ast.Attribute)):
        value = fold(node, env)
        if value is not None:
            found.extend(value)
            return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, complex):
            found.extend((node.value.real, node.value.imag))
        elif isinstance(node.value, str):
            found.extend(float(m) for m in _DECIMAL_IN_TEXT.findall(node.value))
        return
    if isinstance(node, ast.Name):
        if env is not None:
            for expr in (env(node.id) or [])[:1]:
                _collect(expr, None, found, depth + 1)
        return
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            _collect(node.func.value, env, found, depth + 1)
        if callee(node) in _WRAPPER_METHODS:
            return
        args = node.args[:1] if callee(node) in WRAPPERS else node.args
        for arg in args:
            _collect(arg, env, found, depth + 1)
        return
    for child in ast.iter_child_nodes(node):
        _collect(child, env, found, depth + 1)


def unwrap(node: ast.AST) -> ast.AST:
    """Look through array and type wrappers: ``xp.asarray(x, dtype=d)`` gives ``x``."""
    while True:
        if isinstance(node, ast.Call):
            name = callee(node)
            if name in _WRAPPER_METHODS and isinstance(node.func, ast.Attribute):
                node = node.func.value
                continue
            if name in WRAPPERS and node.args:
                node = node.args[0]
                continue
        return node


def _written(node: ast.AST) -> list:
    """The numbers of a literal as (value, digits after the point), in order."""
    found = []
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            text = repr(n.value)
            if "e" in text or "." not in text:
                return []
            found.append((n.value, len(text.split(".")[1])))
    return found


def refines(old_node: ast.AST, new: list, within: float = 1e-5) -> bool:
    """Whether each new number is the old one written with more digits.

    It must round back to the old one and differ by less than ``within``,
    so ``3.14`` becoming ``3.1449`` is still a moved answer.
    """
    old, signed = _written(old_node), numbers(old_node)
    if not old or not len(old) == len(signed) == len(new):
        return False
    if any((a < 0) != (b < 0) for a, b in zip(signed, new)):
        return False
    return all(
        isinstance(b, float) and round(abs(b), digits) == abs(a)
        and abs(abs(b) - abs(a)) <= within * abs(a)
        for (a, digits), b in zip(old, new) if a != b
    )


def same_numbers(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    return all(x == y or (x != x and y != y) for x, y in zip(a, b))


def describe_change(old: list, new: list) -> str:
    """Say how far the numbers moved."""
    if len(old) != len(new):
        return f"{len(old)} number(s) before, {len(new)} after"
    moved = [(x, y) for x, y in zip(old, new) if not same_numbers([x], [y])]
    worst = 0.0
    for x, y in moved:
        scale = max(abs(x), abs(y))
        try:
            if scale and math.isfinite(scale):
                worst = max(worst, abs(x - y) / scale)
        except OverflowError:  # integers too long for a float
            worst = max(worst, float(abs(x - y) * 1000 // scale) / 1000)
    return f"{len(moved)} of {len(old)} number(s) moved, largest relative change {worst:.3g}"
