"""Compare two versions of a Python file and report what now passes that did not."""

from __future__ import annotations

import ast
import copy
import difflib
import math
import re
from collections import Counter
from pathlib import PurePosixPath

from .findings import Finding
from .inventory import Inventory, collect, is_expected_name
from .values import (
    WRAPPERS,
    callee,
    describe_change,
    dotted,
    fold,
    is_literal,
    numbers,
    refines,
    same_numbers,
    src,
    unwrap,
)

_TOL_PART = re.compile(r"(tol|tols|tolerance|tolerances|rtol|atol|xtol|ftol|gtol)$")
_TOL_WORDS = {
    "eps", "epsilon", "thresh", "threshold", "precision", "prec", "accuracy", "acc",
    "places", "decimal", "decimals", "digits",
}
_RESULTS = re.compile(r"(^|_)(results?|reference|expected|golden|baselines?|truth)(_|$)", re.I)
_ARRAY_ALIAS = re.compile(r"\b(?:numpy|xp|jnp|cp)\.")
_FILLS = {"zeros": 0, "zeros_like": 0, "ones": 1, "ones_like": 1}
_DIGIT_PARTS = {"places", "decimal", "decimals", "digits", "significant", "nsig", "sig"}
_DIGIT_PARAMS = {"places", "decimal", "significant"}
_APPROXIMATE = {
    "approx", "assert_allclose", "assert_close", "xp_assert_close", "assert_almost_equal",
    "assert_array_almost_equal", "assert_approx_equal", "assertAlmostEqual", "isclose",
    "allclose", "assert_quantity_allclose", "quantity_allclose", "math.isclose",
}
_DEFAULTS = {
    "approx": {"rel": 1e-6, "abs": 1e-12},
    "assert_allclose": {"rtol": 1e-7, "atol": 0.0},
    "isclose": {"rtol": 1e-5, "atol": 1e-8},
    "allclose": {"rtol": 1e-5, "atol": 1e-8},
    "math.isclose": {"rel_tol": 1e-9, "abs_tol": 0.0},
    "assert_almost_equal": {"decimal": 7},
    "assert_array_almost_equal": {"decimal": 6},
    "assert_approx_equal": {"significant": 7},
    "assertAlmostEqual": {"places": 7},
}


def name_parts(name: str) -> list:
    name = name.rsplit(".", 1)[-1]
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [p for p in re.split(r"[_\d]+", name.lower()) if p]


def looks_like_tolerance(name: str) -> bool:
    return any(_TOL_PART.search(p) or p in _TOL_WORDS for p in name_parts(name))


def _smaller_is_looser(name: str, used_as_digits: bool, values) -> bool:
    parts = set(name_parts(name))
    if used_as_digits or parts & _DIGIT_PARTS:
        return True
    if parts & {"precision", "prec", "accuracy"}:
        return all(isinstance(v, int) and v >= 1 for v in values)
    return False


def _loosest(values, smaller_is_looser: bool):
    return min(values) if smaller_is_looser else max(values)


def _direction(old, new, smaller_is_looser: bool) -> str:
    """'looser', 'tighter' or 'same' for two sets of candidate values."""
    before = _loosest(old, smaller_is_looser)
    after = _loosest(new, smaller_is_looser)
    if before == after or (before != before and after != after):
        return "same"
    wider = after < before if smaller_is_looser else after > before
    return "looser" if wider else "tighter"


def _literals(node: ast.AST) -> list:
    """The numbers written in an expression, leaving out indexes such as ``x[0]``."""
    indexes = {
        id(n) for s in ast.walk(node) if isinstance(s, ast.Subscript) for n in ast.walk(s.slice)
    }
    return sorted(
        repr(n.value) for n in ast.walk(node)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float) and id(n) not in indexes
    )


def _cases(node: ast.AST) -> list:
    """Each value an expression written as ``a if flag else b`` can take."""
    node = unwrap(node)
    if isinstance(node, ast.IfExp):
        return _cases(node.body) + _cases(node.orelse)
    return [node]


class _Spelling(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if callee(node) == "sqrt" and len(node.args) == 1 and not node.keywords:
            return ast.BinOp(node.args[0], ast.Pow(), ast.Constant(0.5))
        return node


def _spelled(node: ast.AST) -> str:
    return _ARRAY_ALIAS.sub("np.", src(_Spelling().visit(copy.deepcopy(node))))


def _without_default(name: str, node: ast.AST) -> ast.AST:
    """``x = d if x is None else x`` sets the default ``d``."""
    if isinstance(node, ast.IfExp):
        for branch, other in ((node.body, node.orelse), (node.orelse, node.body)):
            if isinstance(branch, ast.Name) and branch.id == name:
                return other
    return node


def _only_zero(value) -> bool:
    return value is not None and not any(value)


def _earlier_bindings(scope, name: str, line: int) -> list:
    """What a name holds at ``line``, following ``x = f(x)`` back to where x began."""
    if scope is None or name in scope.params:
        return []
    found = []
    for value, at in reversed(scope.constants.get(name, [])):
        if at > line:
            continue
        found.append(value)
        if not any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(value)):
            break
    return found


def _same_expression(old: ast.AST, new: ast.AST) -> bool:
    """Whether two expressions that cannot be evaluated differ only in spelling.

    Moving from ``np`` to ``xp``, or adding a flag to a call, leaves the written
    numbers alone and is not reported.
    """
    if _spelled(old) == _spelled(new):
        return True
    written = _literals(old)
    return bool(written) and written == _literals(new)


def _scaled_direction(old: ast.AST, new: ast.AST) -> str:
    """Direction of ``10 * eps`` becoming ``1000 * eps`` when eps is unknown."""
    if isinstance(old, ast.BinOp) and isinstance(new, ast.BinOp) and type(old.op) is type(new.op):
        if isinstance(old.op, (ast.Mult, ast.Div)):
            pairs = [(old.left, new.left, old.right, new.right)]
            if isinstance(old.op, ast.Mult):
                pairs.append((old.right, new.right, old.left, new.left))
            for a, b, other_a, other_b in pairs:
                x, y = fold(a), fold(b)
                if x and y and src(other_a) == src(other_b):
                    result = _direction(x, y, False)
                    return result
            if isinstance(old.op, ast.Div) and src(old.left) == src(new.left):
                x, y = fold(old.right), fold(new.right)
                if x and y:
                    return _direction(x, y, True)
    return "unknown"


def _pair(old: list, new: list, key, text, fuzzy=None) -> list:
    """Pair items across versions: identical first, then same key in order, then similar."""
    remaining_new = list(new)
    remaining_old = []
    exact = Counter((key(n), n.text) for n in new)
    used: Counter = Counter()
    for item in old:
        mark = (key(item), item.text)
        if used[mark] < exact[mark]:
            used[mark] += 1
        else:
            remaining_old.append(item)
    skip = Counter(used)
    leftover = []
    for item in remaining_new:
        mark = (key(item), item.text)
        if skip[mark]:
            skip[mark] -= 1
        else:
            leftover.append(item)

    pairs = []
    by_key: dict = {}
    for item in leftover:
        by_key.setdefault(key(item), []).append(item)
    unmatched = []
    for item in remaining_old:
        candidates = by_key.get(key(item))
        if candidates:
            pairs.append((item, candidates.pop(0)))
        else:
            unmatched.append(item)
    if fuzzy:
        free = [n for group in by_key.values() for n in group]
        for item in unmatched:
            scored = [
                (difflib.SequenceMatcher(None, text(item), text(n), autojunk=False).ratio(), i)
                for i, n in enumerate(free) if fuzzy(n) == fuzzy(item)
            ]
            if scored:
                ratio, index = max(scored, key=lambda s: (s[0], -s[1]))
                if ratio >= 0.8:
                    pairs.append((item, free.pop(index)))
    return pairs


def _is_results_module(path: str) -> bool:
    """Whether a Python file under the tests only stores answers, as ``results/ols.py`` does."""
    pure = PurePosixPath(path)
    if pure.name.startswith(("test_", "conftest", "__init__")):
        return False
    return bool(_RESULTS.search(pure.stem)) or any(_RESULTS.search(p) for p in pure.parts[:-1])


def _same_call(old: ast.AST, new: ast.AST) -> bool:
    """Whether both sides store named answers, as in ``Bunch(params=..., bse=...)``."""
    return (
        isinstance(old, ast.Call) and isinstance(new, ast.Call) and src(old.func) == src(new.func)
        and not old.args and not new.args and bool(old.keywords)
    )


def _on_self(inventory: Inventory, scope: str, node: ast.AST) -> list:
    """What ``self.x`` was set to in this method or another one of the same class."""
    name = dotted(node) if isinstance(node, ast.Attribute) else ""
    if not name.startswith(("self.", "cls.")):
        return []
    group = scope.rpartition(".")[0]
    plain = name.partition(".")[2]
    found = []
    for other, held in inventory.scopes.items():
        if other == scope or other.rpartition(".")[0] == group:
            found += [value for value, _ in held.constants.get(name, [])]
        if other == group:
            found += [value for value, _ in held.constants.get(plain, [])]
    return found


class _Comparison:
    def __init__(self, path: str, old: Inventory, new: Inventory, support: dict | None = None):
        self.path = path
        self.old = old
        self.new = new
        self.holds_answers = _is_results_module(path)
        self.findings: list = []
        self.tolerance_names = old.tolerance_names | new.tolerance_names
        self.digit_names = old.digit_names | new.digit_names
        self.expected_names = old.expected_names | new.expected_names
        self.arithmetic_names = old.arithmetic_names | new.arithmetic_names
        self.input_names = old.input_names | new.input_names
        self.existing_scopes = set(old.scopes)
        self.support = support or {}

    def add(self, line, kind, direction, old, new, scope, note="", explained=""):
        self.findings.append(
            Finding(self.path, line, kind, direction, _clip(old), _clip(new), scope, note, explained)
        )

    def setup_changed(self, scope: str) -> str:
        """What else changed that the answers in ``scope`` depend on, if anything did."""
        empty: Counter = Counter()
        if self.old.other_numbers.get(scope, empty) != self.new.other_numbers.get(scope, empty):
            return "other numbers in the same test also changed, so its inputs may differ"
        if self.old.other_words.get(scope, empty) != self.new.other_words.get(scope, empty):
            return "a setting or name in the same test also changed, so its inputs may differ"
        found = self.new.scopes.get(scope)
        group = scope.rpartition(".")[0]
        for name in sorted(self.new.helpers.get(scope, ())):
            old, new = self.old.scopes.get(name), self.new.scopes.get(name)
            if old and new and old.text != new.text:
                return f"the helper {name.rpartition('.')[2]} it calls also changed"
            module, original = self.new.imports.get(name, ("", ""))
            if original in self.support.get(module, ()):
                return f"the helper {name} it calls also changed"
        for argument in found.arguments if found else ():
            for name in dict.fromkeys((f"{group}.{argument}" if group else argument, argument)):
                old, new = self.old.scopes.get(name), self.new.scopes.get(name)
                if old and new and old.text != new.text:
                    return f"the fixture {argument} it uses also changed"
            if argument in self.support.get("conftest", ()):
                return f"the fixture {argument} it uses also changed"
        return ""

    def run(self) -> list:
        self.tolerance_calls()
        self.constants()
        self.expectations()
        self.bounds()
        self.tables()
        self.skips()
        return self.findings

    # Tolerances written at the call.

    def tolerance_calls(self) -> None:
        key = lambda t: (t.scope, t.anchor)
        pairs = _pair(
            self.old.tolerances, self.new.tolerances, key, lambda t: t.anchor,
            fuzzy=lambda t: (t.scope, t.call),
        )
        for before, after in pairs:
            self.tolerance_pair(before, after)

    def _values(self, inventory: Inventory, scope: str, node: ast.AST):
        found = inventory.scopes.get(scope)
        return fold(node, found.lookup if found else None)

    def tolerance_pair(self, before, after) -> None:
        if before.call != after.call:
            return  # a changed helper is judged by the expectation checks
        if _checks_itself(before) and not _checks_itself(after):
            return  # the old check could not fail, so any real one is stricter
        parameters = list(dict.fromkeys([*before.args, *after.args]))
        looser, unknown, tighter = [], [], []
        defaults = _DEFAULTS.get(before.call, {})
        for parameter in parameters:
            old_node, new_node = before.args.get(parameter), after.args.get(parameter)
            if old_node is not None and new_node is not None and src(old_node) == src(new_node):
                continue
            smaller = parameter in _DIGIT_PARAMS
            old_value = self._effective(self.old, before, parameter, defaults)
            new_value = self._effective(self.new, after, parameter, defaults)
            old_text = src(old_node) if old_node is not None else _default_text(old_value)
            new_text = src(new_node) if new_node is not None else _default_text(new_value)
            if old_value is not None and new_value is not None:
                direction = _direction(old_value, new_value, smaller)
                if before.call == "assertNotAlmostEqual" and direction != "same":
                    direction = "looser" if direction == "tighter" else "tighter"
            elif not smaller and (_only_zero(new_value) or _below(new_node, old_value)):
                direction = "tighter"
            elif old_node is not None and new_node is not None:
                if self._renamed(after.scope, old_node, new_node):
                    continue
                direction = _scaled_direction(old_node, new_node)
                if direction == "unknown" and _same_expression(old_node, new_node):
                    continue
            elif old_node is not None and after.open:
                direction, new_text = "unknown", f"set by {after.open}"
            else:
                continue
            old_text = self._with_value(old_text, old_node, old_value)
            new_text = self._with_value(new_text, new_node, new_value)
            entry = (f"{parameter}={old_text}", f"{parameter}={new_text}")
            {"looser": looser, "unknown": unknown, "tighter": tighter}.get(direction, []).append(entry)
        chosen = looser or unknown
        if not chosen:
            return
        explained = ""
        if before.anchor != after.anchor and self.setup_changed(after.scope):
            explained = "the test was rewritten and now compares something else"
        note = ""
        if tighter:
            note = "also tightened: " + ", ".join(f"{a} to {b}" for a, b in tighter)
        self.add(
            after.line, "tolerance", "looser" if looser else "unknown",
            ", ".join(a for a, _ in chosen), ", ".join(b for _, b in chosen), after.scope, note,
            explained,
        )

    @staticmethod
    def _with_value(text: str, node, value) -> str:
        """Show the number behind a name: ``rtol`` as ``rtol (1e-06)``."""
        if node is None or value is None or numbers(node) or len(value) != 1:
            return text
        return f"{text} ({value[0]:g})"

    def _renamed(self, scope: str, old_node, new_node) -> bool:
        """Whether the new name was bound to the expression it replaces."""
        found = self.new.scopes.get(scope)
        if not (found and isinstance(new_node, ast.Name)):
            return False
        bound = found.lookup(new_node.id)
        return bool(bound) and _spelled(bound[0]) == _spelled(old_node)

    def _effective(self, inventory, record, parameter, defaults):
        node = record.args.get(parameter)
        if node is not None:
            return self._values(inventory, record.scope, node)
        if parameter == "rel" and "abs" in record.args:
            return (0.0,)  # approx ignores rel when only abs is given
        if parameter in defaults and not record.open:
            if record.call == "assertAlmostEqual" and "delta" in record.args:
                return None
            return (defaults[parameter],)
        return None

    # Tolerances and expected answers held in names.

    def constants(self) -> None:
        for scope_name, new_scope in self.new.scopes.items():
            old_scope = self.old.scopes.get(scope_name)
            if old_scope is None:
                continue
            for name, new_values in new_scope.constants.items():
                old_values = old_scope.constants.get(name)
                if not old_values:
                    continue
                for (old_node, _), (new_node, line) in _pair_values(old_values, new_values):
                    if _picks_among(new_node, old_values):
                        continue
                    self.constant(scope_name, name, old_node, new_node, line)

    def constant(self, scope, name, old_node, new_node, line) -> None:
        if name == "pytestmark" or (name == "args" and scope == ""):
            return
        old_node, new_node = _without_default(name, old_node), _without_default(name, new_node)
        if isinstance(old_node, ast.Dict) and isinstance(new_node, ast.Dict):
            old_items = _dict_items(old_node)
            for key, value in _dict_items(new_node).items():
                if key in old_items and src(old_items[key]) != src(value):
                    self.constant(scope, f"{name}[{key}]", old_items[key], value, value.lineno)
            return
        if _only_escaped(old_node, new_node) or _only_gained_records(old_node, new_node):
            return
        base = name.split("[", 1)[0]
        keys = name[len(base):]
        marks = {(scope, base), ("*", base)}
        used_as_tolerance = bool(marks & self.tolerance_names)
        named = looks_like_tolerance(base) or bool(
            keys and looks_like_tolerance(keys.strip("[]'\""))
        )
        label = f"{name} = "
        if used_as_tolerance or named:
            if not used_as_tolerance and _is_text(new_node):
                return  # a name or a version, not an amount
            stops = set(name_parts(keys.strip("[]'\"") or base)) & {"gtol", "ftol", "xtol"}
            if stops and not used_as_tolerance:
                return  # tells an optimizer when to stop; it judges no result
            step_size = (
                not used_as_tolerance
                and base in self.arithmetic_names
                and set(name_parts(base)) & {"eps", "epsilon"}
            )
            if step_size:
                return
            old_value = self._values(self.old, scope, old_node)
            new_value = self._values(self.new, scope, new_node)
            smaller = _smaller_is_looser(
                name, bool(marks & self.digit_names), (old_value or ()) + (new_value or ())
            )
            if old_value is not None and new_value is not None:
                direction = _direction(old_value, new_value, smaller)
            elif not smaller and (_only_zero(new_value) or _below(new_node, old_value)):
                return
            elif old_value is None and new_value is None:
                direction = _scaled_direction(old_node, new_node)
                if direction == "unknown" and not numbers(new_node):
                    return
            else:
                direction = "unknown"
            if direction == "unknown" and _same_expression(old_node, new_node):
                return
            if direction in ("looser", "unknown"):
                explained = ""
                if not named and (direction == "unknown" or marks & self.input_names):
                    explained = "the value also sets the test up; it only scales the tolerance"
                self.add(line, "tolerance-constant", direction, label + src(old_node),
                         label + src(new_node), scope, explained=explained)
            return
        if self.holds_answers and _same_call(old_node, new_node):
            old_items = {k.arg: k.value for k in old_node.keywords if k.arg}
            for keyword in new_node.keywords:
                if keyword.arg in old_items:
                    self.constant(scope, f"{name}[{keyword.arg}]", old_items[keyword.arg],
                                  keyword.value, keyword.value.lineno)
            return
        inferred = self.holds_answers or (
            bool(marks & self.expected_names) and not marks & self.input_names
        )
        if is_expected_name(base) or inferred:
            if is_literal(old_node):
                self.expected_change(scope, old_node, new_node, line, label)

    # Expected answers written at the assertion.

    def expectations(self) -> None:
        key = lambda c: (c.scope, c.actual)
        same, old_left, new_left = _by_answer(self.old.checks, self.new.checks, key)
        for before, after in same + _pair(old_left, new_left, key, lambda c: c.actual):
            if before.exact and not after.exact and after.call in _APPROXIMATE | {"assert =="}:
                old_numbers = numbers(before.expected)
                if any(isinstance(v, float) for v in old_numbers):
                    self.add(after.line, "tolerance", "looser", before.text, after.text, after.scope,
                             "an exact comparison became an approximate one")
            self.expected_change(
                after.scope, before.expected, after.expected, after.line, "",
                before.text, after.text, after.actual,
            )

    def expected_change(self, scope, old_node, new_node, line, label, old_text="", new_text="",
                        actual=""):
        old_scope, new_scope = self.old.scopes.get(scope), self.new.scopes.get(scope)
        old_env = old_scope.lookup if old_scope else None
        new_env = new_scope.lookup if new_scope else None
        if src(old_node) == src(new_node):
            return
        if isinstance(old_node, ast.Dict) and isinstance(new_node, ast.Dict):
            old_items, new_items = _dict_items(old_node), _dict_items(new_node)
            if set(old_items) <= set(new_items):  # judge each entry, and ignore new ones
                for key, value in old_items.items():
                    self.expected_change(scope, value, new_items[key], line, f"{label}[{key}] ")
                return
        if not is_literal(old_node):
            return
        old_numbers = numbers(old_node, old_env)
        resolved = new_node
        held = unwrap(new_node)
        on_self = _on_self(self.new, scope, held)
        if on_self or isinstance(held, (ast.Name, ast.IfExp)):
            if on_self:
                bound = on_self
            elif isinstance(held, ast.Name):
                bound = _earlier_bindings(new_scope, held.id, line) or (
                    new_env(held.id) if new_env else None
                ) or []
            else:
                bound = [held]
            if not bound:
                return  # a loop variable, fixture or import: its value is not visible here
            cases = [case for value in bound for case in _cases(value)]
            if any(same_numbers(old_numbers, numbers(case)) for case in cases):
                return  # the same answer, now held in a name, a row or a branch
            if len(cases) > 1 and all(is_literal(case) for case in cases):
                return  # a written-out table of cases
            resolved = next((value for value in bound if is_literal(value)), bound[0])
        if self._filled_with(resolved, old_numbers, new_env):
            return
        written = unwrap(resolved)
        text = isinstance(written, ast.Constant) and isinstance(written.value, str)
        computed = not (text or is_literal(resolved))
        new_numbers = [] if computed else numbers(resolved, new_env)
        if not old_numbers or same_numbers(old_numbers, new_numbers):
            return
        inputs_moved = self.setup_changed(scope)
        if not (computed or text) and inputs_moved and len(old_numbers) != len(new_numbers):
            return  # a different case altogether, not the same answer moved
        old_text = old_text or label + src(old_node)
        new_text = new_text or label + src(new_node)
        if computed:
            circular = _calls(resolved) & _calls(ast.parse(actual, mode="eval")) if actual else set()
            if circular:
                self.add(line, "expected-value", "unknown", old_text, new_text, scope,
                         f"the answer is now computed with {min(circular)}, which the test checks")
            else:
                self.add(line, "expected-value", "unknown", old_text, new_text, scope,
                         explained="a written-out answer was replaced by a computed one")
            return
        if not text and refines(old_node, new_numbers):
            return  # the same answer, written out with more digits
        note = "the expected text changed" if text else describe_change(old_numbers, new_numbers)
        explained = inputs_moved
        if not text and not explained and refines(resolved, old_numbers, within=1e-3):
            explained = "the same answer, written with fewer digits"
        self.add(line, "expected-value", "changed", old_text, new_text, scope, note, explained)

    def _filled_with(self, node, old_numbers, env) -> bool:
        """Whether ``zeros_like(x)`` or ``full_like(x, v)`` writes the old answer."""
        if not (isinstance(node, ast.Call) and old_numbers):
            return False
        name = callee(node)
        if name in _FILLS:
            return all(v == _FILLS[name] for v in old_numbers)
        given = [k.value for k in node.keywords if k.arg == "fill_value"] or node.args[1:2]
        if name in ("full", "full_like") and given:
            value = unwrap(given[0])
            if isinstance(value, ast.Name):
                values = [v for bound in (env(value.id) if env else None) or []
                          for v in numbers(bound)]
            else:
                values = numbers(value)
            return all(v in values for v in old_numbers)
        return False

    # Limits in assertions such as ``assert error < 1e-6``.

    def bounds(self) -> None:
        key = lambda b: (b.scope, b.expr, b.upper)
        judged = []
        for before, after in _pair(self.old.bounds, self.new.bounds, key, lambda b: b.expr):
            old_value = self._values(self.old, before.scope, before.node)
            new_value = self._values(self.new, after.scope, after.node)
            if src(before.node) == src(after.node):
                continue
            if old_value is None or new_value is None:
                direction = _scaled_direction(before.node, after.node)
                if not after.upper and direction != "unknown":
                    direction = "looser" if direction == "tighter" else "tighter"
            else:
                direction = _direction(old_value, new_value, not after.upper)
            judged.append((before, after, direction))
        # In ``a < x < b`` one end can rise while the other does: the range moved.
        tightened = {(a.scope, a.text) for _, a, direction in judged if direction == "tighter"}
        for before, after, direction in judged:
            if direction != "looser":
                continue
            kind = "tolerance" if after.tolerance_like else "bound"
            explained = "" if after.tolerance_like else self.setup_changed(after.scope)
            if (after.scope, after.text) in tightened:
                self.add(after.line, kind, "changed", before.text, after.text, after.scope,
                         "the allowed range moved", explained)
            else:
                self.add(after.line, kind, "looser", before.text, after.text, after.scope,
                         explained=explained)

    # Parametrize tables.

    def tables(self) -> None:
        old_tables: dict = {}
        for table in self.old.tables:
            old_tables.setdefault((table.scope, table.names), []).append(table)
        seen: Counter = Counter()
        for table in self.new.tables:
            mark = (table.scope, table.names)
            index = seen[mark]
            seen[mark] += 1
            candidates = old_tables.get(mark, [])
            if index < len(candidates):
                self.table(candidates[index], table)

    def _threshold_is_input(self, scope: str, name: str) -> bool:
        """A ``threshold`` handed to the code under test is a setting, not a tolerance."""
        mark = (scope, name)
        judges = mark in self.tolerance_names
        return "thresh" in name.lower() and mark in self.input_names and not judges

    def table(self, before, after) -> None:
        names = after.names
        judged = [
            i for i, n in enumerate(names)
            if is_expected_name(n) or re.match(r"^(result|results|output|out|res|y_true)\d*$", n, re.I)
            or ((after.scope, n) in self.expected_names and (after.scope, n) not in self.input_names)
        ]
        tolerances = [
            i for i, n in enumerate(names)
            if looks_like_tolerance(n) and not self._threshold_is_input(after.scope, n)
        ]
        judged = [i for i in judged if i not in tolerances]
        inputs = [i for i in range(len(names)) if i not in judged and i not in tolerances]
        if not inputs or not (judged or tolerances):
            return
        rows: dict = {}
        for cells, _ in before.rows:
            rows.setdefault(tuple(src(cells[i]) for i in inputs), []).append(cells)
        for cells, line in after.rows:
            matches = rows.get(tuple(src(cells[i]) for i in inputs))
            if not matches:
                continue
            old_cells = matches.pop(0)
            row = ", ".join(src(cells[i]) for i in inputs)
            for i in judged:
                self.expected_change(
                    after.scope, old_cells[i], cells[i], line, f"{names[i]}="
                )
            for i in tolerances:
                if src(old_cells[i]) == src(cells[i]):
                    continue
                old_value = self._values(self.old, after.scope, old_cells[i])
                new_value = self._values(self.new, after.scope, cells[i])
                if _only_zero(new_value) and old_value is None:
                    continue
                if old_value is None or new_value is None:
                    direction = _scaled_direction(old_cells[i], cells[i])
                    if direction == "unknown" and _same_expression(old_cells[i], cells[i]):
                        continue
                else:
                    smaller = _smaller_is_looser(
                        names[i], (after.scope, names[i]) in self.digit_names, old_value + new_value
                    )
                    direction = _direction(old_value, new_value, smaller)
                if direction in ("looser", "unknown"):
                    self.add(line, "tolerance", direction, f"{names[i]}={src(old_cells[i])}",
                             f"{names[i]}={src(cells[i])}", after.scope, f"row ({row})")

    # Skips and expected failures.

    def skips(self) -> None:
        before: dict = {}
        for skip in self.old.skips:
            before.setdefault((skip.scope, skip.name), []).append(skip)
        after: dict = {}
        for skip in self.new.skips:
            if skip.scope in self.existing_scopes:
                after.setdefault((skip.scope, skip.name), []).append(skip)
        added = []
        removed: dict = {}
        for mark, skips in after.items():
            earlier = before.pop(mark, [])
            unmatched, changed = _unmatched_skips(earlier, skips)
            for old, new in changed:
                if _applies_less(old, new):
                    continue
                self.add(new.line, "skip", "unknown", old.text, new.text, new.scope,
                         "the condition changed")
            added += unmatched
            removed.setdefault(mark[0], []).extend(earlier)
        for (scope, _), earlier in before.items():
            removed.setdefault(scope, []).extend(earlier)
        guarded = {s.condition for s in self.old.skips
                   if not s.scope and "importorskip" in s.name}
        for skip in added:
            if "importorskip" in skip.name and skip.condition in guarded:
                continue  # the whole file already needed this module
            if removed.get(skip.scope):
                old = removed[skip.scope].pop(0)
                if _same_skip(old, skip):
                    continue
                self.add(skip.line, "skip", "unknown", old.text, skip.text, skip.scope,
                         "one skip replaced another")
                continue
            if " on row (" in skip.name and not self._row_existed(skip):
                continue
            self.add(skip.line, "skip", "disabled", "runs", skip.text, skip.scope)

    def _row_existed(self, skip) -> bool:
        row = skip.name.split(" on row (", 1)[1][:-1]
        return any(
            ", ".join(src(c) for c in cells) == row
            for table in self.old.tables if table.scope == skip.scope
            for cells, _ in table.rows
        )


def _only_escaped(old, new) -> bool:
    """Whether the same message is now passed through ``re.escape`` for matching."""
    return (
        isinstance(new, ast.Call) and src(new.func) in ("re.escape", "escape")
        and len(new.args) == 1 and src(new.args[0]) == src(old)
    )


def _only_gained_records(old, new) -> bool:
    """Whether a table of labelled rows kept every row it had and gained more.

    A row counts as labelled when it starts with text; a plain matrix that gains
    a row is a different answer.
    """
    def rows(node):
        if not isinstance(node, (ast.Tuple, ast.List)) or not node.elts:
            return None
        for row in node.elts:
            if not (isinstance(row, (ast.Tuple, ast.List)) and row.elts
                    and isinstance(row.elts[0], ast.Constant) and isinstance(row.elts[0].value, str)):
                return None
        return [src(row) for row in node.elts]

    before, after = rows(old), rows(new)
    if not before or not after or len(after) <= len(before):
        return False
    remaining = iter(after)
    return all(row in remaining for row in before)


def _checks_itself(record) -> bool:
    """Whether a call such as ``assert_allclose(x, x)`` compares a value with itself."""
    try:
        call = ast.parse(record.text, mode="eval").body
    except (SyntaxError, ValueError):
        return False
    if not isinstance(call, ast.Call) or len(call.args) < 2 or is_literal(call.args[0]):
        return False
    return src(call.args[0]) == src(call.args[1])


def _condition(skip):
    """The expression that decides a skip: None when it always applies."""
    try:
        node = ast.parse(skip.text, mode="eval").body
    except (SyntaxError, ValueError):
        return False
    if not isinstance(node, ast.Call):
        return None
    if [k.arg for k in node.keywords if k.arg not in ("reason", "msg", "strict", "condition")]:
        return False
    named = [k.value for k in node.keywords if k.arg == "condition"]
    given = named or [a for a in node.args if not isinstance(a, (ast.Constant, ast.JoinedStr))]
    if not given or _always_true(given[0]):
        return None
    return given[0]


def _always_true(node) -> bool:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return any(_always_true(v) for v in node.values)
    return isinstance(node, ast.Constant) and node.value is True


def _applies_less(old, new) -> bool:
    """Whether the new skip covers only part of what the old one covered.

    ``xfail`` to ``xfail(cond)`` and ``skipif(a)`` to ``skipif(a and b)`` both
    switch a test back on somewhere and off nowhere.
    """
    if old.name != new.name:
        return False
    before, after = _condition(old), _condition(new)
    if before is False or after is False or after is None:
        return False
    if before is None:
        return True
    return (
        isinstance(after, ast.BoolOp) and isinstance(after.op, ast.And)
        and src(before) in [src(v) for v in after.values]
    )


def _same_skip(old, new) -> bool:
    """Whether one spelling of a skip became another that applies to the same runs.

    ``pytest.skip("why")`` at the top becomes ``@pytest.mark.skip(reason="why")``,
    and ``unittest.skipIf(a, "why")`` becomes ``pytest.mark.skipif(a, reason="why")``.
    """
    names = [s.text for s in (old, new)]
    if all(re.fullmatch(r"[\w.]+", n) and "." in n for n in names) and _mark(old) == _mark(new):
        return True  # one ready-made skip, now imported from another module
    if {_mark(old), _mark(new)} == {"skipIf", "skipif"}:
        before, after = _condition(old), _condition(new)
        return bool(before) and bool(after) and _plain_names(before) == _plain_names(after)
    if not (old.always and new.always):
        return False
    return _reason(old) is not None and _reason(old) == _reason(new)


def _mark(skip) -> str:
    return skip.text.split("(", 1)[0].rsplit(".", 1)[-1]


class _SortedChoices(ast.NodeTransformer):
    def visit_Tuple(self, node):
        return ast.Tuple(sorted(node.elts, key=src), node.ctx)


def _plain_names(node) -> str:
    """A condition without the parts that do not change when it applies.

    ``shutil.which(x)`` reads as ``which(x)``, ``_READY()`` as ``_ready``, and
    ``platform.system() == "Linux"`` as ``sys.platform == "linux"``.
    """
    text = src(node).lower()
    text = re.sub(r"\bplatform\.system\(\)|\bsys\.platform\b", "platform", text)
    text = re.sub(r"\b[a-z_]\w*\.(?=[a-z_]\w*\()", "", text).replace("()", "")
    try:
        return src(_SortedChoices().visit(ast.parse(text, mode="eval").body))
    except SyntaxError:
        return text


def _reason(skip):
    try:
        node = ast.parse(skip.text, mode="eval").body
    except (SyntaxError, ValueError):
        return None
    if not isinstance(node, ast.Call):
        return None
    given = [k.value for k in node.keywords if k.arg in ("reason", "msg")] + node.args[:1]
    if given and isinstance(given[0], ast.Constant):
        return given[0].value
    return None


def _only_moved_prefix(old, new) -> bool:
    before, after = _condition(old), _condition(new)
    return bool(before) and bool(after) and _plain_names(before) == _plain_names(after)


def _unmatched_skips(earlier: list, skips: list) -> tuple:
    """Take from ``earlier`` what ``skips`` still has.

    Returns the added skips and the (old, new) pairs whose condition changed,
    leaving in ``earlier`` the ones that were removed.
    """
    def take(skip, same):
        match = next((old for old in earlier if same(old, skip)), None)
        if match is not None:
            earlier.remove(match)
        return match

    rest = [s for s in skips if not take(s, lambda o, n: (o.condition, o.text) == (n.condition, n.text))]
    rest = [s for s in rest if not take(s, lambda o, n: o.condition == n.condition)]
    rest = [s for s in rest if not take(s, _only_moved_prefix)]
    rest = [s for s in rest if not take(s, _same_skip)]
    added, changed = [], []
    for skip in rest:
        old = take(skip, lambda o, n: o.text == n.text)
        if old is None and len(rest) == 1 and len(earlier) == 1:
            old = earlier.pop()
        if old is None:
            added.append(skip)
        else:
            changed.append((old, skip))
    return added, changed


def _default_text(value) -> str:
    return "default" if value is None else f"{value[0]:g} (default)"


def _by_answer(old: list, new: list, key) -> tuple:
    """Pair checks of one expression that write the same answer, before pairing by position.

    A test often asserts one variable several times for different cases, and a
    rewrite can reorder or drop cases.
    """
    free = list(new)
    pairs, old_left = [], []
    for before in old:
        match = next(
            (n for n in free if key(n) == key(before) and _same_answer(before.expected, n.expected)),
            None,
        )
        if match is None:
            old_left.append(before)
        else:
            free.remove(match)
            pairs.append((before, match))
    return pairs, old_left, free


def _is_text(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


_WHOLE_FLOAT = re.compile(r"(?<![\w.])(\d+)\.0+(?![\w.])")


def _same_answer(old: ast.AST, new: ast.AST) -> bool:
    if _is_text(old) and _is_text(new):  # printed output that says 500.0 where it said 500
        return _WHOLE_FLOAT.sub(r"\1", old.value) == _WHOLE_FLOAT.sub(r"\1", new.value)
    if not (is_literal(old) and is_literal(new)):
        return False
    values = numbers(old)
    return bool(values) and same_numbers(values, numbers(new))


def _picks_among(node: ast.AST, old_values: list) -> bool:
    """Whether ``min(a, b)`` replaces an ``if`` that bound the name to ``a`` or ``b``."""
    if not (isinstance(node, ast.Call) and dotted(node.func) in ("min", "max")):
        return False
    return {src(a) for a in node.args} == {src(value) for value, _ in old_values}


class _WidestEpsilon(ast.NodeTransformer):
    """Stand single precision in for ``finfo(dtype).eps`` when the dtype is a variable."""

    def visit_Attribute(self, node):
        value = node.value
        if node.attr == "eps" and isinstance(value, ast.Call) and callee(value) == "finfo":
            return ast.Constant(2.0 ** -23)
        return self.generic_visit(node)


def _below(node, old_value) -> bool:
    """Whether a new tolerance built on machine epsilon is under the old number."""
    if node is None or old_value is None:
        return False
    widest = fold(_WidestEpsilon().visit(copy.deepcopy(node)))
    return widest is not None and max(widest) < max(old_value)


def _pair_values(old: list, new: list) -> list:
    """Pair successive assignments to one name, leaving unchanged ones out."""
    old_left = list(old)
    new_left = list(new)
    for same in (lambda o, n: src(o) == src(n), _same_answer):
        unmatched = []
        for node, line in new_left:
            match = next((o for o in old_left if same(o[0], node)), None)
            if match is None:
                unmatched.append((node, line))
            else:
                old_left.remove(match)
        new_left = unmatched
    return list(zip(old_left, new_left))


def _calls(node: ast.AST) -> set:
    """Names of the functions an expression calls, leaving out plain array helpers."""
    plain = {"array", "asarray", "len", "float", "int", "abs", "sum", "max", "min", "round",
             "list", "tuple", "set", "sorted", "str", "mean", "std", "sqrt", "shape"}
    found = {callee(n).rsplit(".", 1)[-1] for n in ast.walk(node) if isinstance(n, ast.Call)}
    return found - plain - WRAPPERS - _FILLS.keys() - {""}


def _dict_items(node: ast.Dict) -> dict:
    return {src(k): v for k, v in zip(node.keys, node.values) if k is not None}


def _clip(text: str, limit: int = 240) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def changed_functions(old_source: str, new_source: str) -> set:
    """Names of the functions both versions of a support file have, but written differently."""
    old, new = collect(old_source), collect(new_source)
    return {n for n, s in old.scopes.items() if n and s.text
            and n in new.scopes and s.text != new.scopes[n].text}


def compare_python(path: str, old_source: str, new_source: str, support: dict | None = None) -> list:
    """Compare two versions of a test file.

    ``support`` maps the name of each changed support file to its changed functions.
    """
    old, new = collect(old_source), collect(new_source)
    found = _Comparison(path, old, new, support).run()
    return list(dict.fromkeys(found))
