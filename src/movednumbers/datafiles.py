"""Say whether the numbers in a reference data file moved, and by how much."""

from __future__ import annotations

import ast
import difflib
import gzip
import hashlib
import io
import json
import math
import re
import struct
import zipfile
import zlib
from collections import Counter
from pathlib import PurePosixPath

from .findings import Finding
from .values import describe_change, same_numbers

TEXT_TYPES = {".csv", ".tsv", ".txt", ".dat", ".ecsv"}
PARSED_TYPES = TEXT_TYPES | {".json", ".npy", ".npz"}
OPAQUE_TYPES = {".nc", ".h5", ".hdf5", ".fits", ".parquet", ".pkl", ".pickle", ".mat", ".feather"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".tif", ".tiff"}

_DATA_DIRS = {
    "tests", "test", "testing", "reference", "references", "expected", "golden", "baseline",
    "baselines", "baseline_images", "regression", "fixtures", "test_data", "testdata",
}
_IMAGE_DIRS = {"baseline", "baselines", "baseline_images", "expected", "golden", "reference"}
_DATA_NAME = re.compile(r"(^|[_\-.])(reference|expected|golden|baseline|truth)([_\-.]|$)", re.I)
_NOT_DATA = re.compile(
    r"^(requirements.*\.txt|cmakelists\.txt|manifest.*|license.*|readme.*|package(-lock)?\.json|"
    r"tsconfig.*\.json|.*lock\.json|constraints.*\.txt|sources\.(txt|json)|top_level\.txt)$",
    re.I,
)
_SPLIT = re.compile(r"[,;|=\t ]+")
_FORTRAN = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)[dD][-+]?\d+$")
_WITH_UNIT = re.compile(r"^([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(%|[A-Za-z]{1,3})$")
_LFS = b"version https://git-lfs.github.com/spec/"
_MANY_PAIRS = 4_000_000
MAX_BYTES = 64_000_000


def suffix_of(path: str) -> str:
    name = PurePosixPath(path).name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return PurePosixPath(name).suffix


def is_reference_data(path: str) -> bool:
    pure = PurePosixPath(path)
    suffix = suffix_of(path)
    if suffix not in PARSED_TYPES | OPAQUE_TYPES | IMAGE_TYPES:
        return False
    if _NOT_DATA.match(pure.name) or pure.name.startswith("."):
        return False
    folders = {p.lower() for p in pure.parts[:-1]}
    if folders & {"doc", "docs"} and not folders & {"tests", "test"}:
        return False
    if suffix in IMAGE_TYPES:
        return bool(folders & _IMAGE_DIRS)
    return bool(folders & _DATA_DIRS) or bool(_DATA_NAME.search(pure.name))


class Unreadable(Exception):
    pass


def compare_data(path: str, old: bytes, new: bytes | None) -> list:
    """Return the finding for a changed or removed data file, if its values moved."""
    if new is None:
        return [_finding(path, 0, "file present", "file removed")]
    if old == new:
        return []
    if old.startswith(_LFS) or new.startswith(_LFS):
        if _stored_id(old) == _stored_id(new):
            return []
        return [_opaque(path, old, new, "stored with Git LFS, so its contents are not in this repository")]
    suffix = suffix_of(path)
    if suffix not in PARSED_TYPES:
        return [_opaque(path, old, new, "contents not compared for this file type")]
    try:
        if path.lower().endswith(".gz"):
            old, new = _gunzip(old), _gunzip(new)
        if suffix in TEXT_TYPES | {".json"} and old.rstrip() == new.rstrip():
            return []
        if max(len(old), len(new)) > MAX_BYTES:
            return [_opaque(path, old, new, "too large to compare")]
        if suffix in TEXT_TYPES:
            return _compare_text(path, old, new)
        if suffix == ".json":
            return _compare_json(path, old, new)
        if suffix == ".npy":
            return _compare_arrays(path, {"": _read_npy(old)}, {"": _read_npy(new)})
        return _compare_arrays(path, _read_npz(old), _read_npz(new))
    except (Unreadable, ValueError, OSError, EOFError, RecursionError, LookupError, TypeError,
            ArithmeticError, MemoryError, struct.error, zipfile.BadZipFile, zlib.error,
            SyntaxError) as error:
        reason = str(error) if isinstance(error, Unreadable) else type(error).__name__
        return [_opaque(path, old, new, f"contents could not be read ({reason})")]


def _stored_id(data: bytes) -> str:
    """The content hash of a file, read from the pointer when Git LFS holds it."""
    if data.startswith(_LFS):
        found = re.search(rb"oid sha256:([0-9a-f]{64})", data)
        return found.group(1).decode() if found else repr(data)
    return hashlib.sha256(data).hexdigest()


def _finding(path, line, old, new, note="", direction="changed", explained="") -> Finding:
    return Finding(path, line, "reference-data", direction, old, new, note=note,
                   explained=explained)


def _opaque(path, old, new, note) -> Finding:
    return _finding(path, 0, f"{len(old)} bytes", f"{len(new)} bytes", note, "unknown")


def _gunzip(data: bytes) -> bytes:
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as handle:
        out = handle.read(MAX_BYTES + 1)
    return out


def _number(token: str):
    token = token.strip("[](){}\"'")
    if _FORTRAN.match(token):
        token = re.sub("[dD]", "e", token)
    try:
        return float(token)
    except ValueError:
        return None


def _tokens(line: str):
    numeric, words = [], []
    for token in _SPLIT.split(line.strip()):
        if not token:
            continue
        value = _number(token)
        united = _WITH_UNIT.match(token) if value is None else None
        if united:
            numeric.append(float(united[1]))
            words.append(united[2])
        elif value is None:
            words.append(token)
        else:
            numeric.append(value)
    return numeric, words


def _rows(data: bytes) -> list:
    if b"\x00" in data:
        raise Unreadable("binary content")
    lines = data.decode("utf-8", errors="replace").splitlines()
    return [
        (i, line, _tokens(line)) for i, line in enumerate(lines, 1)
        if line.strip() and not line.lstrip().startswith(("#", "%", "//"))
    ]


def _key(tokens) -> tuple:
    numeric, words = tokens
    return (tuple("nan" if v != v else v for v in numeric), tuple(words))


def _matching_rows(old: list, new: list) -> list:
    """Pair rows with the same words and width, as (old index, new index, length)."""
    if old == new:
        return [(0, 0, len(old))]
    if len(old) * len(new) <= _MANY_PAIRS:
        return difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()
    waiting: dict = {}
    for index, shape in enumerate(new):
        waiting.setdefault(shape, []).append(index)
    followers = {shape: iter(indexes) for shape, indexes in waiting.items()}
    pairs = []
    for index, shape in enumerate(old):
        partner = next(followers.get(shape, iter(())), None)
        if partner is not None:
            pairs.append((index, partner, 1))
    return pairs


def _compare_text(path: str, old: bytes, new: bytes) -> list:
    old_rows, new_rows = _rows(old), _rows(new)
    old_keys = [_key(t) for _, _, t in old_rows]
    new_keys = [_key(t) for _, _, t in new_rows]
    available: dict = {}
    for key in new_keys:
        available[key] = available.get(key, 0) + 1
    gone = []
    for index, key in enumerate(old_keys):
        if available.get(key):
            available[key] -= 1
        else:
            gone.append(index)
    if not gone:
        return []  # reformatted, reordered or extended: every old row is still there
    fresh = []
    for index, key in enumerate(new_keys):
        if available.get(key):
            available[key] -= 1
            fresh.append(index)
    old_left = [old_rows[i] for i in gone]
    new_left = [new_rows[i] for i in fresh]
    before, after, line, unmatched = [], [], 0, 0
    blocks = _matching_rows(
        [tuple(t[1]) + (len(t[0]),) for _, _, t in old_left],
        [tuple(t[1]) + (len(t[0]),) for _, _, t in new_left],
    )
    paired = 0
    for a, b, size in blocks:
        for offset in range(size):
            old_numbers = old_left[a + offset][2][0]
            number, _, (new_numbers, _) = new_left[b + offset]
            paired += 1
            if old_numbers and not same_numbers(old_numbers, new_numbers):
                before.extend(old_numbers)
                after.extend(new_numbers)
                line = line or number
    unmatched = sum(1 for _, _, (numeric, _) in old_left if numeric) - sum(
        1 for a, _, size in blocks
        for offset in range(size) if old_left[a + offset][2][0]
    )
    if not before and not unmatched:
        return []
    notes = []
    if before:
        notes.append(describe_change(before, after))
    if unmatched:
        notes.append(f"{unmatched} row(s) of numbers removed or reshaped")
    return [_finding(path, line, f"{len(old_rows)} data rows", f"{len(new_rows)} data rows",
                     "; ".join(notes))]


def _leaves(value, prefix, out) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _leaves(item, f"{prefix}.{key}", out)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _leaves(item, f"{prefix}[{index}]", out)
    else:
        out[prefix] = value


def _is_answer(value) -> bool:
    return isinstance(value, (bool, int, float)) or (
        isinstance(value, str) and _number(value) is not None
    )


_HASH = re.compile(r"^[0-9a-f]{32,128}$", re.I)


def _read_json(data: bytes):
    try:
        return json.loads(data)
    except json.JSONDecodeError:  # commas before a closing bracket are a common slip
        return json.loads(re.sub(rb",(\s*[\]}])", rb"\1", data))


def _compare_json(path: str, old: bytes, new: bytes) -> list:
    old_leaves: dict = {}
    new_leaves: dict = {}
    _leaves(_read_json(old), "$", old_leaves)
    _leaves(_read_json(new), "$", new_leaves)
    before, after, removed, hashes, others, where = [], [], 0, 0, 0, ""
    gone: Counter = Counter()
    added = Counter(v for k, v in new_leaves.items()
                    if k not in old_leaves and type(v) in (int, float))
    for key, value in old_leaves.items():
        numeric = type(value) in (int, float)
        if key not in new_leaves:
            others += type(value) is bool
            if numeric:
                gone[value] += 1
            continue
        other = new_leaves[key]
        if numeric and type(other) in (int, float):
            if not same_numbers([value], [other]):
                before.append(value)
                after.append(other)
                where = where or key
        elif numeric and value != other:
            removed += 1
        elif isinstance(value, str) and _HASH.match(value) and value != other:
            hashes += 1
            where = where or key
        elif type(other) is not type(value) or other != value:
            if type(value) is bool or value is None and _is_answer(other) or (
                isinstance(value, str) and _number(value) is not None
                and (not isinstance(other, str) or _number(value) != _number(other))
            ):
                others += 1
                where = where or key
    if not gone - added:
        gone = Counter()  # keys were renamed or moved; every number is still there
    if not (before or removed or hashes or others or gone):
        return []
    notes = []
    if gone:
        notes.append(f"{gone.total()} number(s) under keys that are no longer there")
    replaced = 0 < gone.total() <= added.total() and not (before or removed or hashes or others)
    if before:
        notes.append(describe_change(before, after) + f"; first at {where}")
    if removed:
        notes.append(f"{removed} number(s) replaced by text or nothing")
    if hashes:
        notes.append(f"{hashes} stored hash(es) changed")
    if others:
        notes.append(f"{others} true/false, empty or quoted value(s) changed")
    return [_finding(path, 0, f"{len(old_leaves)} values", f"{len(new_leaves)} values",
                     "; ".join(notes),
                     explained="the file was laid out anew under other keys" if replaced else "")]


_DTYPES = {"f2": "e", "f4": "f", "f8": "d", "i1": "b", "i2": "h", "i4": "i", "i8": "q",
           "u1": "B", "u2": "H", "u4": "I", "u8": "Q", "b1": "?", "c8": "f", "c16": "d"}


def _read_npy(data: bytes):
    """Parse the .npy format directly. Object arrays are never unpickled."""
    if data[:6] != b"\x93NUMPY":
        raise Unreadable("not an npy file")
    width = 2 if data[6] == 1 else 4
    length = int.from_bytes(data[8 : 8 + width], "little")
    start = 8 + width + length
    header = ast.literal_eval(data[8 + width : start].decode("latin-1"))
    descr, shape = header["descr"], header["shape"]
    if not isinstance(descr, str) or descr[1:] not in _DTYPES:
        raise Unreadable("unsupported dtype")
    kind = descr[1:]
    count = math.prod(shape) * (2 if kind[0] == "c" else 1)
    order = ">" if descr[0] == ">" else "<"
    size = struct.calcsize(order + _DTYPES[kind])
    if count * size > len(data) - start:
        raise Unreadable("truncated")
    values = struct.unpack_from(f"{order}{count}{_DTYPES[kind]}", data, start)
    return (descr, tuple(shape), header.get("fortran_order"), values)


def _read_npz(data: bytes) -> dict:
    arrays = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(i.file_size for i in archive.infolist()) > MAX_BYTES * 4:
            raise Unreadable("too large")
        for name in archive.namelist():
            arrays[name.removesuffix(".npy")] = _read_npy(archive.read(name))
    return arrays


def _only_rows_added(values, shape, new_values, new_shape) -> bool:
    """Whether every old row of an array is still in the longer new one."""
    if not shape or len(shape) != len(new_shape) or shape[1:] != new_shape[1:]:
        return False
    if new_shape[0] <= shape[0]:
        return False

    def rows(flat, count):
        width = len(flat) // count if count else 0
        return Counter(
            tuple("nan" if v != v else v for v in flat[i * width : (i + 1) * width])
            for i in range(count)
        )

    return not rows(values, shape[0]) - rows(new_values, new_shape[0])


def _compare_arrays(path: str, old: dict, new: dict) -> list:
    notes = []
    for name, (descr, shape, order, values) in old.items():
        label = f"{name}: " if name else ""
        if name not in new:
            notes.append(f"{label}array removed")
            continue
        new_descr, new_shape, new_order, new_values = new[name]
        if shape != new_shape:
            if not (order or new_order) and _only_rows_added(values, shape, new_values, new_shape):
                continue
            notes.append(f"{label}shape {shape} became {new_shape}")
        elif order != new_order and len(shape) > 1:
            notes.append(f"{label}memory order changed, values not compared")
        elif not same_numbers(list(values), list(new_values)):
            notes.append(label + describe_change(list(values), list(new_values)))
        elif descr[1:] != new_descr[1:]:
            notes.append(f"{label}dtype {descr} became {new_descr}")
    if not notes:
        return []
    return [_finding(path, 0, f"{len(old)} array(s)", f"{len(new)} array(s)", "; ".join(notes[:6]))]
