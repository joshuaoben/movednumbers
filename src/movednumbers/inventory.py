"""Collect, scope by scope, the things in a Python file that decide what passes."""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field

from .values import WRAPPERS, callee, dotted, is_literal, numbers, src

_LOOSER_WHEN_SMALLER = {"places", "decimal", "significant"}
_EXPECTED_NAME = re.compile(
    r"^(expected|expect|exp|desired|reference|ref|answer|truth|gold|golden|want|wanted|"
    r"target|correct|known)(_|\d|$)|(_expected|_exp|_ref|_reference|_truth|_desired|"
    r"_true|_answer)\d*$",
    re.IGNORECASE,
)
_PARAM_EXPECTED = re.compile(r"^(result|results|output|out|res|y_true|val_true)\d*$", re.IGNORECASE)
_EXACT_CALLS = {
    "assertEqual", "assertEquals", "assert_equal", "assert_array_equal", "assertListEqual",
    "assertTupleEqual", "assertDictEqual", "assertSequenceEqual", "array_equal",
    "assert_series_equal", "assert_frame_equal", "assertSetEqual", "assert_identical",
}
_APPROX_CALLS = {
    "assert_allclose", "assert_close", "xp_assert_close", "assert_almost_equal",
    "assert_array_almost_equal", "assert_approx_equal", "assertAlmostEqual",
    "assertAlmostEquals", "isclose", "allclose", "assert_quantity_allclose",
    "quantity_allclose", "assert_array_almost_equal_nulp", "assert_array_max_ulp",
}
_CHECK_CALLS = _EXACT_CALLS | _APPROX_CALLS | {"xp_assert_equal", "assert_"}
_OPERAND_KEYWORDS = ("actual", "desired", "expected", "first", "second", "x", "y", "a", "b")


def is_expected_name(name: str) -> bool:
    return bool(_EXPECTED_NAME.search(name))


@dataclass
class Tolerance:
    scope: str
    call: str
    anchor: str
    actual: str
    text: str
    line: int
    args: dict  # parameter name -> expression node
    open: str = ""  # a ``**settings`` argument that could not be read


@dataclass
class Check:
    scope: str
    call: str
    exact: bool
    actual: str
    expected: ast.AST
    text: str
    line: int


@dataclass
class Bound:
    scope: str
    expr: str
    upper: bool
    node: ast.AST
    text: str
    line: int
    tolerance_like: bool


@dataclass
class Skip:
    scope: str
    name: str
    condition: str
    line: int
    text: str
    always: bool = False  # nothing in the test runs before or around it


@dataclass
class Table:
    """One parametrize decorator: argument names and the written-out rows."""

    scope: str
    names: tuple
    rows: list  # (cells, line)


@dataclass
class Scope:
    name: str
    parent: "Scope | None"
    constants: dict = field(default_factory=dict)  # name -> [(node, line)]
    params: dict = field(default_factory=dict)  # name -> [nodes] from parametrize
    arguments: tuple = ()
    text: str = ""  # the whole function, decorators included

    def lookup(self, name: str):
        scope = self
        while scope is not None:
            if name in scope.params:
                return scope.params[name]
            if name in scope.constants:
                return [node for node, _ in scope.constants[name]][-1:]
            scope = scope.parent
        return None


@dataclass
class Inventory:
    scopes: dict = field(default_factory=dict)  # qualified name -> Scope
    tolerances: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    bounds: list = field(default_factory=list)
    skips: list = field(default_factory=list)
    tables: list = field(default_factory=list)
    # Sets of (scope that binds the name, name), so one function's ``x`` is not another's.
    tolerance_names: set = field(default_factory=set)
    digit_names: set = field(default_factory=set)
    expected_names: set = field(default_factory=set)
    opening_calls: set = field(default_factory=set)
    input_names: set = field(default_factory=set)  # names handed to the code under test
    arithmetic_names: set = field(default_factory=set)
    other_numbers: dict = field(default_factory=dict)  # scope -> numbers outside expectations
    other_words: dict = field(default_factory=dict)  # scope -> short strings outside expectations
    helpers: dict = field(default_factory=dict)  # scope -> names of functions it calls
    imports: dict = field(default_factory=dict)  # name -> last part of the module it comes from


def collect(source: str) -> Inventory:
    tree = ast.parse(source)
    inventory = Inventory()
    _walk_scope(inventory, tree, Scope("", None), decorators=())
    return inventory


def _walk_scope(inventory: Inventory, node, scope: Scope, decorators) -> None:
    inventory.scopes[scope.name] = scope
    nested = []
    statements = []
    stack = list(reversed(node.body))
    while stack:
        item = stack.pop()
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nested.append(item)
            continue
        statements.append(item)
        _bind(scope, item)
        stack.extend(reversed(list(ast.iter_child_nodes(item))))

    for decorator in decorators:
        _decorator(inventory, scope, decorator)

    body = [s for s in node.body if not (
        isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
    )]
    if body and isinstance(body[0], ast.Expr):
        inventory.opening_calls.add(id(body[0].value))

    for item in statements:
        if isinstance(item, ast.Call):
            _inputs(inventory, scope, item)

    handled: set = set()
    for item in statements:
        if isinstance(item, ast.Assert):
            _assert(inventory, scope, item.test, item, handled)
        elif isinstance(item, ast.Call) and id(item) not in handled:
            _call(inventory, scope, item, handled=handled)
        elif isinstance(item, ast.BinOp):
            for side in (item.left, item.right):
                if isinstance(side, ast.Name):
                    inventory.arithmetic_names.add(side.id)

    for value, line in scope.constants.get("pytestmark", []):
        marks = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
        for mark in marks:
            _skip_mark(inventory, scope, mark, line)
    _setup_numbers(inventory, scope, statements)

    seen: dict = {}
    for child in nested:
        qualified = f"{scope.name}.{child.name}" if scope.name else child.name
        seen[qualified] = seen.get(qualified, 0) + 1
        if seen[qualified] > 1:
            qualified = f"{qualified}#{seen[qualified]}"
        inner = Scope(qualified, scope)
        if not isinstance(child, ast.ClassDef):
            _defaults(inner, child)
            inner.arguments = tuple(a.arg for a in child.args.posonlyargs + child.args.args)
            inner.text = src(child)
        for decorator in child.decorator_list:
            _parametrize_values(inventory, scope, inner, decorator)
        _walk_scope(inventory, child, inner, child.decorator_list)


def _use(names: set, scope: Scope, name: str) -> None:
    """Record that ``name``, as seen from ``scope``, is used in a particular way."""
    if "." in name:
        names.add(("*", name))
        owner, _, plain = name.partition(".")
        while owner in ("self", "cls") and scope.parent is not None:
            scope = scope.parent
            if plain in scope.constants:  # set in the body of the test class
                names.add((scope.name, plain))
                break
        return
    while scope is not None:
        if name in scope.constants or name in scope.params:
            names.add((scope.name, name))
            return
        scope = scope.parent


def _use_value(names: set, scope: Scope, node: ast.AST) -> None:
    """Record how a plain name, or a value kept on the test class, is used."""
    if isinstance(node, ast.Name):
        _use(names, scope, node.id)
    elif isinstance(node, ast.Attribute) and dotted(node).startswith(("self.", "cls.")):
        _use(names, scope, dotted(node))


_ONLY_LOOKS = {"assertTrue", "len", "print", "isnan", "isinf", "isfinite", "isinstance"}


def _inputs(inventory: Inventory, scope: Scope, node: ast.Call) -> None:
    name = callee(node)
    if name in _CHECK_CALLS or name in WRAPPERS or name in _ONLY_LOOKS:
        return
    keywords = [k.value for k in node.keywords if k.arg not in ("desired", "expected")]
    for value in [*node.args, *keywords]:
        _use_value(inventory.input_names, scope, value)


def _factors(node):
    """Names that set the size of a tolerance: the whole argument or a term of it.

    A name inside a call, such as ``x`` in ``eps * abs(x).max()``, scales the
    tolerance by the data and is not itself a tolerance.
    """
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = dotted(node)
        if name:
            yield name
    elif isinstance(node, ast.UnaryOp):
        yield from _factors(node.operand)
    elif isinstance(node, ast.BinOp):
        yield from _factors(node.left)
        if not isinstance(node.op, ast.Pow):
            yield from _factors(node.right)
    elif isinstance(node, ast.IfExp):
        yield from _factors(node.body)
        yield from _factors(node.orelse)
    elif isinstance(node, ast.Call) and callee(node) in ("max", "min"):
        for arg in node.args:
            yield from _factors(arg)


def _bind(scope: Scope, item) -> None:
    targets = []
    if isinstance(item, ast.Assign):
        targets = [(t, item.value) for t in item.targets]
    elif isinstance(item, ast.AnnAssign) and item.value is not None:
        targets = [(item.target, item.value)]
    for target, value in targets:
        if isinstance(target, (ast.Name, ast.Attribute)):
            name = dotted(target)
            if name:
                scope.constants.setdefault(name, []).append((value, item.lineno))
        elif (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
        ):
            for one, each in zip(target.elts, value.elts):
                if isinstance(one, ast.Name):
                    scope.constants.setdefault(one.id, []).append((each, item.lineno))


def _defaults(scope: Scope, function) -> None:
    args = function.args
    positional = args.posonlyargs + args.args
    pairs = list(zip(positional[len(positional) - len(args.defaults):], args.defaults))
    pairs += [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None]
    for arg, default in pairs:
        scope.constants.setdefault(arg.arg, []).append((default, default.lineno))


def _parametrize_parts(scope: Scope, decorator):
    """Return (names, row nodes) for a parametrize decorator, or None."""
    if not isinstance(decorator, ast.Call) or callee(decorator) != "parametrize":
        return None
    keywords = {k.arg: k.value for k in decorator.keywords}
    args = list(decorator.args)
    names_node = args[0] if args else keywords.get("argnames")
    values = args[1] if len(args) > 1 else keywords.get("argvalues")
    if isinstance(names_node, ast.Constant) and isinstance(names_node.value, str):
        names = tuple(n.strip() for n in names_node.value.split(",") if n.strip())
    elif isinstance(names_node, (ast.List, ast.Tuple)):
        names = tuple(e.value for e in names_node.elts if isinstance(e, ast.Constant))
    else:
        return None
    if isinstance(values, ast.Name):
        bound = scope.lookup(values.id)
        values = bound[0] if bound else None
    if not names or not isinstance(values, (ast.List, ast.Tuple)):
        return None
    return names, values.elts


def _cells(row, width: int):
    """Split a parametrize row into cells, looking through pytest.param."""
    if isinstance(row, ast.Call) and callee(row) == "param":
        return list(row.args)
    if width == 1:
        return [row]
    if isinstance(row, (ast.Tuple, ast.List)):
        return list(row.elts)
    return None


def _parametrize_values(inventory, outer: Scope, inner: Scope, decorator) -> None:
    parts = _parametrize_parts(outer, decorator)
    if parts is None:
        return
    names, rows = parts
    table = Table(inner.name, names, [])
    columns: dict = {name: [] for name in names}
    for row in rows:
        cells = _cells(row, len(names))
        if cells is None or len(cells) != len(names):
            continue
        table.rows.append((cells, row.lineno))
        for name, cell in zip(names, cells):
            columns[name].append(cell)
        if isinstance(row, ast.Call):
            for keyword in row.keywords:
                if keyword.arg == "marks":
                    marks = keyword.value
                    marks = marks.elts if isinstance(marks, (ast.List, ast.Tuple)) else [marks]
                    for mark in marks:
                        label = ", ".join(src(c) for c in cells)
                        _skip_mark(inventory, inner, mark, row.lineno, row_label=label)
    inner.params.update({k: v for k, v in columns.items() if v})
    inventory.tables.append(table)


def _is_skip_name(name: str) -> bool:
    last = name.rsplit(".", 1)[-1].lower()
    return ("skip" in last or "xfail" in last or last == "expectedfailure") and last != "skip_header"


def _skip_mark(inventory, scope: Scope, node, line: int, row_label: str = "") -> None:
    if isinstance(node, ast.Name) and not _is_skip_name(node.id):
        held = (scope.lookup(node.id) or [None])[-1]
        if held is not None and not isinstance(held, ast.Name):
            node = held  # ``slow = pytest.mark.skip`` used as ``@slow``
    target = node.func if isinstance(node, ast.Call) else node
    name = dotted(target)
    if not name or not _is_skip_name(name):
        return
    condition = ""
    if isinstance(node, ast.Call):
        last = name.rsplit(".", 1)[-1].lower()
        positional = node.args
        if last in ("skip", "skiptest"):
            positional = []  # the only argument is the reason
        elif last in ("skipif", "skipunless"):
            positional = node.args[:1]
        args = [src(a) for a in positional if not _is_message(a)]
        args += [
            f"{k.arg}={src(k.value)}" for k in node.keywords
            if k.arg not in ("reason", "msg", "strict")
        ]
        condition = ", ".join(args)
    if row_label:
        name = f"{name} on row ({row_label})"
    always = not condition and not row_label
    inventory.skips.append(Skip(scope.name, name, condition, line, src(node), always))


def _is_message(node) -> bool:
    if isinstance(node, ast.JoinedStr):
        return True
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and " " in node.value


def _decorator(inventory, scope: Scope, decorator) -> None:
    _skip_mark(inventory, scope, decorator, decorator.lineno)


def _assert(inventory, scope, test, statement, handled) -> None:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        for value in test.values:
            _assert(inventory, scope, value, statement, handled)
        return
    if isinstance(test, ast.Call):
        name = callee(test)
        inner = test
        if name in ("all", "any"):
            if test.args:
                _assert(inventory, scope, test.args[0], statement, handled)
                return
            if isinstance(test.func, ast.Attribute):
                _assert(inventory, scope, test.func.value, statement, handled)
                return
        handled.add(id(inner))
        _call(inventory, scope, inner, handled=handled)
        return
    if not isinstance(test, ast.Compare):
        return
    operands = [test.left, *test.comparators]
    for operator, left, right in zip(test.ops, operands, operands[1:]):
        if isinstance(operator, ast.Eq):
            _equality(inventory, scope, left, right, statement, handled)
        elif isinstance(operator, (ast.Lt, ast.LtE)):
            _bound(inventory, scope, left, right, True, statement)
        elif isinstance(operator, (ast.Gt, ast.GtE)):
            _bound(inventory, scope, left, right, False, statement)


def _equality(inventory, scope, left, right, statement, handled) -> None:
    approx = None
    for side in (left, right):
        if isinstance(side, ast.Call) and callee(side) == "approx":
            approx = side
    if approx is not None:
        other = right if approx is left else left
        handled.add(id(approx))
        _call(inventory, scope, approx, actual=src(other), handled=handled)
    for side in (left, right):
        _use_value(inventory.expected_names, scope, side)
    _expectation(
        inventory, scope, "assert ==", approx is None, left, right, statement.lineno, src(statement)
    )


def _expectation(inventory, scope, call, exact, left, right, line, text) -> None:
    left_literal, right_literal = is_literal(left), is_literal(right)
    approx_side = [
        isinstance(n, ast.Call) and callee(n) == "approx" for n in (left, right)
    ]
    if right_literal and not left_literal:
        actual, expected = left, right
    elif left_literal and not right_literal:
        actual, expected = right, left
    elif approx_side[0] != approx_side[1]:
        actual, expected = (right, left) if approx_side[0] else (left, right)
    elif not left_literal:
        actual, expected = left, right  # computed; kept so a removed literal can be matched
    else:
        return
    inventory.checks.append(Check(scope.name, call, exact, src(actual), expected, text, line))


def _bound(inventory, scope, left, right, upper: bool, statement) -> None:
    """Record ``expr < limit`` (upper) or ``expr > limit`` (not upper)."""
    for expr, limit, is_upper in ((left, right, upper), (right, left, not upper)):
        text = src(expr)
        tolerance_like = is_upper and bool(
            re.search(r"\babs\(|\bfabs\(|\babsolute\(|\bnorm\(|err|diff|resid", text)
        )
        named = tolerance_like and isinstance(limit, ast.Name)
        plain = _is_plain_number(limit) and not _is_plain_number(expr)
        if not plain and (not (named or _is_limit(limit)) or _is_limit(expr)):
            continue
        if isinstance(limit, ast.Name):
            _use(inventory.tolerance_names, scope, limit.id)
        inventory.bounds.append(
            Bound(scope.name, text, is_upper, limit, src(statement), statement.lineno, tolerance_like)
        )
        if tolerance_like:
            _difference(inventory, scope, expr, statement)
        return


def _is_plain_number(node) -> bool:
    """Whether an expression is built from written numbers alone."""
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.UnaryOp):
        return _is_plain_number(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_plain_number(node.left) and _is_plain_number(node.right)
    return False


def _is_limit(node) -> bool:
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.UnaryOp):
        return _is_limit(node.operand)
    if isinstance(node, ast.Name):
        return bool(re.search(r"tol|eps|thresh|limit|max|min", node.id, re.IGNORECASE))
    if isinstance(node, ast.BinOp):
        return (_is_limit(node.left) and (_is_limit(node.right) or bool(dotted(node.right)))) or (
            _is_limit(node.right) and bool(dotted(node.left))
        )
    return False


def _difference(inventory, scope, expr, statement) -> None:
    """In ``abs(value - 1.5) < tol`` the literal 1.5 is an expected answer."""
    for node in ast.walk(expr):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            left_literal, right_literal = is_literal(node.left), is_literal(node.right)
            if left_literal != right_literal:
                actual, expected = (
                    (node.right, node.left) if left_literal else (node.left, node.right)
                )
                inventory.checks.append(
                    Check(scope.name, "difference", False, src(actual), expected,
                          src(statement), statement.lineno)
                )
            return


def _call(inventory, scope, node: ast.Call, actual: str = "", handled=None) -> None:
    handled = set() if handled is None else handled
    name = callee(node)
    full = dotted(node.func)
    if name in ("skip", "xfail", "skipTest", "importorskip") and (
        full.startswith(("pytest.", "self.")) or full in ("skip", "xfail", "importorskip")
    ):
        condition = src(node.args[0]) if name == "importorskip" and node.args else ""
        inventory.skips.append(
            Skip(scope.name, f"{full}()", condition, node.lineno, src(node),
                 id(node) in inventory.opening_calls)
        )
        return
    if name == "SkipTest":
        inventory.skips.append(Skip(scope.name, "pytest.skip()", "", node.lineno, src(node)))
        return

    for keyword in node.keywords:
        if keyword.arg in ("desired", "expected"):
            _use_value(inventory.expected_names, scope, keyword.value)

    if name == "approx" and node.args:
        _use_value(inventory.expected_names, scope, node.args[0])

    args = _tolerance_args(node, name, full)
    unread = _shared_settings(scope, node, name, args)
    is_family = name in _APPROX_CALLS or name == "approx"
    if args or is_family:
        if not actual:
            actual = src(node.args[0]) if node.args else ""
        anchor_parts = [full or name]
        skip_positions = _positional_tolerances(name, full)
        anchor_parts += [
            src(a) for i, a in enumerate(node.args) if i not in skip_positions
        ]
        anchor_parts += [
            f"{k.arg}={src(k.value)}" for k in node.keywords
            if k.arg and k.arg not in args and k.arg not in ("err_msg", "msg", "reason")
        ]
        if name == "approx":
            anchor_parts.append(f"against {actual}")
        inventory.tolerances.append(
            Tolerance(scope.name, _family(name, full), " | ".join(anchor_parts), actual,
                      src(node), node.lineno, args, unread)
        )
        for parameter, value in args.items():
            for used in _factors(value):
                _use(inventory.tolerance_names, scope, used)
                if parameter in _LOOSER_WHEN_SMALLER:
                    _use(inventory.digit_names, scope, used)

    if name in _CHECK_CALLS or name == "assertTrue":
        _check_call(inventory, scope, node, name, handled)

    if name in ("assertLess", "assertLessEqual", "assert_array_less") and len(node.args) >= 2:
        _bound(inventory, scope, node.args[0], node.args[1], True, node)
    elif name in ("assertGreater", "assertGreaterEqual") and len(node.args) >= 2:
        _bound(inventory, scope, node.args[0], node.args[1], False, node)


def _check_call(inventory, scope, node, name, handled) -> None:
    if name in ("assert_", "assertTrue"):
        if node.args:
            _assert(inventory, scope, node.args[0], node, handled)
        return
    operands = list(node.args[:2])
    keywords = {k.arg: k.value for k in node.keywords}
    for key in _OPERAND_KEYWORDS:
        if len(operands) < 2 and key in keywords:
            operands.append(keywords[key])
    if len(operands) != 2:
        return
    _use_value(inventory.expected_names, scope, operands[1])
    exact = name in _EXACT_CALLS or name == "xp_assert_equal"
    _expectation(inventory, scope, name, exact, operands[0], operands[1], node.lineno, src(node))


def _family(name: str, full: str) -> str:
    if name in ("isclose", "allclose") and full.startswith(("math.", "cmath.")):
        return "math.isclose"
    if name == "assertAlmostEquals":
        return "assertAlmostEqual"
    return name


def _positional_tolerances(name: str, full: str) -> dict:
    if name == "approx":
        return {1: "rel", 2: "abs"}
    if name == "assert_allclose":
        return {2: "rtol", 3: "atol"}
    if name in ("isclose", "allclose") and not full.startswith(("math.", "cmath.")):
        return {2: "rtol", 3: "atol"}
    if name in ("assert_almost_equal", "assert_array_almost_equal"):
        return {2: "decimal"}
    if name == "assert_approx_equal":
        return {2: "significant"}
    if name in ("assertAlmostEqual", "assertAlmostEquals", "assertNotAlmostEqual"):
        return {2: "places"}
    return {}


def _tolerance_args(node: ast.Call, name: str, full: str) -> dict:
    lowered = name.lower()
    comparing = any(w in lowered for w in ("close", "equal", "approx", "assert", "check", "compare"))
    found: dict = {}
    for keyword in node.keywords:
        key = keyword.arg
        if key is None:
            continue
        if (
            key in ("rtol", "atol", "rel_tol", "abs_tol", "xtol", "ftol", "gtol", "tol",
                    "tolerance")
            or (key in ("rel", "abs") and name == "approx")
            or (key in ("delta", "places") and "almost" in lowered)
            or (key == "decimal" and "almost" in lowered)
            or (key == "significant" and "approx" in lowered)
            or (key in ("nulp", "maxulp") and comparing)
            or (key in ("eps", "epsilon") and comparing)
        ):
            found[key] = keyword.value
    for position, key in _positional_tolerances(name, full).items():
        if len(node.args) > position and not any(
            isinstance(a, ast.Starred) for a in node.args[: position + 1]
        ):
            found.setdefault(key, node.args[position])
    return found


def _shared_settings(scope: Scope, node: ast.Call, name: str, args: dict) -> str:
    """Read tolerances passed as ``**settings``, and return what could not be read."""
    unread = ""
    for keyword in node.keywords:
        if keyword.arg is not None:
            continue
        value = keyword.value
        if isinstance(value, ast.Name):
            value = (scope.lookup(value.id) or [None])[-1]
        pairs = _settings(value)
        if pairs is None:
            unread = "**" + src(keyword.value)
            continue
        call = ast.Call(func=node.func, args=[],
                        keywords=[ast.keyword(arg=k, value=v) for k, v in pairs.items()])
        for key, given in _tolerance_args(call, name, "").items():
            args.setdefault(key, given)
    return unread


def _settings(node) -> dict | None:
    if isinstance(node, ast.Dict) and all(
        isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys
    ):
        return {k.value: v for k, v in zip(node.keys, node.values)}
    if (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict"
        and not node.args and all(k.arg for k in node.keywords)
    ):
        return {k.arg: k.value for k in node.keywords}
    return None


def _setup_numbers(inventory, scope: Scope, statements) -> None:
    """Numbers in a scope that set a test up rather than judge its result."""
    judging = [c.expected for c in inventory.checks if c.scope == scope.name]
    judging += [v for t in inventory.tolerances if t.scope == scope.name for v in t.args.values()]
    judging += [b.node for b in inventory.bounds if b.scope == scope.name]
    for name, bound_values in scope.constants.items():
        mark = (scope.name, name)
        if (
            is_expected_name(name)
            or "tol" in name.lower()
            or mark in inventory.tolerance_names
        ):
            judging += [value for value, _ in bound_values]
        elif mark in inventory.expected_names and mark not in inventory.input_names:
            # ``r = f(10)`` is a result, and its 10 an input; ``r = -4.25`` is an answer.
            judging += [
                value for value, _ in bound_values
                if all(callee(n) in WRAPPERS for n in ast.walk(value) if isinstance(n, ast.Call))
            ]
    # Counted by place in the source, so a sign, a sum or a list around a number changes nothing.
    judged = {id(n) for node in judging if node is not None for n in ast.walk(node)}
    inventory.other_numbers[scope.name] = Counter(
        repr(n.value) for n in statements
        if isinstance(n, ast.Constant) and type(n.value) in (int, float) and id(n) not in judged
    )
    judged |= {
        id(n) for s in statements for part in _messages(s) for n in ast.walk(part)
    }
    inventory.other_words[scope.name] = Counter(
        n.value for n in statements
        if isinstance(n, ast.Constant) and type(n.value) is str and id(n) not in judged
        and " " not in n.value
    )
    group = scope.name.rpartition(".")[0]
    called = set()
    for item in statements:
        if isinstance(item, ast.ImportFrom):
            for alias in item.names:
                module = (item.module or "").rpartition(".")[2]
                inventory.imports[alias.asname or alias.name] = (module, alias.name)
        if isinstance(item, ast.Call):
            if isinstance(item.func, ast.Name):
                called.add(item.func.id)
            elif src(item.func).startswith("self.") and group:
                called.add(f"{group}.{src(item.func)[5:]}")
    inventory.helpers[scope.name] = called


def _messages(node) -> list:
    """The parts of a statement that are read by people and change no result."""
    if isinstance(node, ast.Assert):
        return [node.msg] if node.msg else []
    if isinstance(node, ast.Call):
        return [k.value for k in node.keywords
                if k.arg in ("msg", "err_msg", "reason", "match", "id", "ids")]
    return []
